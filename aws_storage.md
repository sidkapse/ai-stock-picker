# Distributed CrewAI Memory on AWS

## High-Level Theory

### Current Setup (Local) and Why It Fails in Distributed Systems

| Memory Type | Current Backend | Problem in Distributed Systems |
|-------------|-----------------|--------------------------------|
| **Short-term** | RAGStorage (ChromaDB on local path) | Each instance has its own filesystem; no shared state |
| **Entity** | RAGStorage (ChromaDB on local path) | Same as above |
| **Long-term** | LTMSQLiteStorage (SQLite file) | SQLite is local, single-writer; not suitable for concurrent multi-process access |

### Target AWS Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    CrewAI Agents (ECS / Lambda / EC2)                │
└─────────────────────────────────────────────────────────────────────┘
                                      │
         ┌────────────────────────────┼────────────────────────────┐
         ▼                            ▼                            ▼
┌─────────────────┐        ┌─────────────────┐        ┌─────────────────┐
│ Short-term      │        │ Entity Memory   │        │ Long-term       │
│ (RAG/vectors)   │        │ (RAG/vectors)   │        │ (structured)    │
└────────┬────────┘        └────────┬────────┘        └────────┬────────┘
         │                          │                          │
         └──────────────────────────┼──────────────────────────┘
                                    │
         ┌──────────────────────────┼──────────────────────────┐
         ▼                          ▼                          ▼
┌─────────────────┐        ┌─────────────────┐        ┌─────────────────┐
│ Amazon OpenSearch│       │ Qdrant Cloud    │        │ Amazon DynamoDB │
│ Service (vector) │       │ or Qdrant on AWS│        │                 │
└─────────────────┘        └─────────────────┘        └─────────────────┘
```

### AWS Service Mapping

| Memory Type | AWS Service | Purpose |
|-------------|-------------|---------|
| Short-term & Entity | **Amazon OpenSearch Service** or **Qdrant** | Vector search, embeddings, semantic retrieval |
| Long-term | **Amazon DynamoDB** | Key-value/document store for task results |

### Why These Services?

- **OpenSearch / Qdrant**: Both support vector similarity search (k-NN). CrewAI uses RAG for short-term and entity memory—embeddings are stored and queried. OpenSearch is fully managed on AWS; Qdrant can be self-hosted on ECS/EC2 or used via Qdrant Cloud.
- **DynamoDB**: Serverless, highly available, scales horizontally. Replaces SQLite for long-term memory (task outcomes, summaries).

---

## Suggested Code Changes

### 1. Create `src/my_stock_picker/storage/aws_memory_storage.py`

```python
"""
AWS-native storage backends for CrewAI memory in distributed systems.
"""

import json
import os
from typing import Any, Dict, List, Optional

from crewai.memory.storage.rag_storage import RAGStorage
from crewai.memory.storage.ltm_sqlite_storage import LTMSQLiteStorage


class LTMDynamoDBStorage(LTMSQLiteStorage):
    """
    Long-term memory using Amazon DynamoDB.
    Environment: CREWAI_LTM_DYNAMODB_TABLE, CREWAI_LTM_DYNAMODB_REGION
    Create table: pk (String) as partition key.
    """
    def __init__(self, table_name=None, region=None, **kwargs):
        super().__init__(db_path=":memory:")
        self._table_name = table_name or os.getenv("CREWAI_LTM_DYNAMODB_TABLE", "crewai-ltm-memory")
        self._region = region or os.getenv("CREWAI_LTM_DYNAMODB_REGION", "us-east-1")
        self._client = None

    def _get_client(self):
        if self._client is None:
            import boto3
            self._client = boto3.client("dynamodb", region_name=self._region)
        return self._client

    def save(self, key: str, value: Any, metadata: Optional[Dict] = None) -> None:
        client = self._get_client()
        item = {"pk": {"S": key}, "value": {"S": json.dumps(value) if not isinstance(value, str) else value}}
        if metadata:
            item["metadata"] = {"S": json.dumps(metadata)}
        client.put_item(TableName=self._table_name, Item=item)

    def load(self, key: str) -> Optional[Any]:
        resp = self._get_client().get_item(TableName=self._table_name, Key={"pk": {"S": key}})
        item = resp.get("Item")
        if not item:
            return None
        val = item.get("value", {}).get("S", "{}")
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val

    def delete(self, key: str) -> None:
        self._get_client().delete_item(TableName=self._table_name, Key={"pk": {"S": key}})


class RAGQdrantStorage(RAGStorage):
    """
    RAG storage using Qdrant (self-hosted on ECS/EC2 or Qdrant Cloud).
    Environment: QDRANT_HOST, QDRANT_PORT, QDRANT_API_KEY (optional)
    """
    def __init__(self, type: str, allow_reset=True, embedder_config=None, crew=None, host=None, port=None, api_key=None, **kwargs):
        super().__init__(type=type, allow_reset=allow_reset, embedder_config=embedder_config, crew=crew, **kwargs)
        self._host = host or os.getenv("QDRANT_HOST", "localhost")
        self._port = port or int(os.getenv("QDRANT_PORT", "6333"))
        self._api_key = api_key or os.getenv("QDRANT_API_KEY")
        self._client = None

    def _initialize_app(self) -> None:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams, PointStruct

        kwargs = {"host": self._host, "port": self._port}
        if self._api_key:
            kwargs["api_key"] = self._api_key
        self._client = QdrantClient(**kwargs)
        if not self._client.collection_exists(self.type):
            self._client.create_collection(
                collection_name=self.type,
                vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
            )

    def search(self, query: str, limit=3, filter=None, score_threshold=0) -> List[Any]:
        query_vector = self.embedder.embed_query(query)
        results, _ = self._client.search(
            collection_name=self.type,
            query_vector=query_vector,
            limit=limit,
            score_threshold=score_threshold,
            query_filter=filter,
        )
        return [{"id": str(p.id), "metadata": (p.payload or {}).get("metadata", {}), "context": (p.payload or {}).get("content", ""), "score": p.score or 0} for p in results]

    def save(self, value: Any, metadata: Dict[str, Any]) -> None:
        import uuid
        from qdrant_client.models import PointStruct

        content = value if isinstance(value, str) else str(value)
        embedding = self.embedder.embed_query(content)
        self._client.upsert(
            collection_name=self.type,
            points=[PointStruct(id=str(uuid.uuid4()), vector=embedding, payload={"content": content, "metadata": metadata or {}})],
        )

    def reset(self) -> None:
        if self.allow_reset and self._client.collection_exists(self.type):
            self._client.delete_collection(self.type)
        self._initialize_app()
```

### 2. Update `crew.py` to Use AWS Storage When Enabled

```python
# Add at top
import os

# In the @crew method, replace memory block with:

embedder_config = {
    "provider": "openai",
    "config": {"model": "text-embedding-3-small"},
}

use_aws = os.getenv("USE_AWS_DISTRIBUTED_MEMORY", "").lower() == "true"

if use_aws:
    from my_stock_picker.storage.aws_memory_storage import LTMDynamoDBStorage, RAGQdrantStorage

    short_term_memory = ShortTermMemory(
        storage=RAGQdrantStorage(type="short_term", allow_reset=True, embedder_config=embedder_config)
    )
    long_term_memory = LongTermMemory(storage=LTMDynamoDBStorage())
    entity_memory = EntityMemory(
        storage=RAGQdrantStorage(type="entity", allow_reset=True, embedder_config=embedder_config)
    )
else:
    short_term_memory = ShortTermMemory(
        storage=RAGStorage(embedder_config=embedder_config, type="short_term", path="./memory/")
    )
    long_term_memory = LongTermMemory(storage=LTMSQLiteStorage(db_path="./memory/long_term_memory_storage.db"))
    entity_memory = EntityMemory(
        storage=RAGStorage(embedder_config=embedder_config, type="entity", path="./memory/")
    )
```

### 3. Add Dependencies (`pyproject.toml`)

```toml
[project.optional-dependencies]
aws = ["boto3", "qdrant-client"]
```

### 4. Usage

1. Install: `pip install boto3 qdrant-client`
2. Run Qdrant: `docker run -p 6333:6333 qdrant/qdrant`
3. Create DynamoDB table:
   ```bash
   aws dynamodb create-table --table-name crewai-ltm-memory \
     --attribute-definitions AttributeName=pk,AttributeType=S \
     --key-schema AttributeName=pk,KeyType=HASH \
     --billing-mode PAY_PER_REQUEST
   ```
4. Set env vars and run:
   ```bash
   export USE_AWS_DISTRIBUTED_MEMORY=true
   export QDRANT_HOST=localhost
   export QDRANT_PORT=6333
   export CREWAI_LTM_DYNAMODB_TABLE=crewai-ltm-memory
   crewai run
   ```

---

## Alternative: Amazon OpenSearch

For fully AWS-native vector storage, use `RAGOpenSearchStorage` instead of `RAGQdrantStorage`. Requires `opensearch-py` and `requests-aws4auth`. Set `OPENSEARCH_HOST` and `OPENSEARCH_REGION`.
