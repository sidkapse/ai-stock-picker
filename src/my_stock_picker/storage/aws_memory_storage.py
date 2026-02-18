"""
AWS-native storage backends for CrewAI memory in distributed systems.

Use these when running CrewAI across multiple instances (ECS, Lambda, EC2).
Configure via environment variables (see README or .env.example).

Required packages (add to pyproject.toml):
  - boto3 (DynamoDB)
  - opensearch-py (OpenSearch) - for RAGOpenSearchStorage
  - qdrant-client (Qdrant) - for RAGQdrantStorage
"""

import json
import os
from typing import Any, Dict, List, Optional

from crewai.memory.storage.rag_storage import RAGStorage
from crewai.memory.storage.ltm_sqlite_storage import LTMSQLiteStorage


# ---------------------------------------------------------------------------
# Long-term memory: Amazon DynamoDB
# ---------------------------------------------------------------------------


class LTMDynamoDBStorage(LTMSQLiteStorage):
    """
    Long-term memory storage using Amazon DynamoDB.
    Drop-in replacement for LTMSQLiteStorage in distributed deployments.

    Create the DynamoDB table first (partition key: pk, type String):
        aws dynamodb create-table --table-name crewai-ltm-memory \
          --attribute-definitions AttributeName=pk,AttributeType=S \
          --key-schema AttributeName=pk,KeyType=HASH \
          --billing-mode PAY_PER_REQUEST

    Environment:
        AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY (or IAM role)
        CREWAI_LTM_DYNAMODB_TABLE - table name (default: crewai-ltm-memory)
        CREWAI_LTM_DYNAMODB_REGION - AWS region (default: us-east-1)

    Note: CrewAI's LTM interface may differ; verify method names (save/load)
    against LTMSQLiteStorage and adapt if needed.
    """

    def __init__(
        self,
        table_name: Optional[str] = None,
        region: Optional[str] = None,
        **kwargs,
    ):
        # LTMSQLiteStorage expects db_path; pass a placeholder for compatibility
        super().__init__(db_path=":memory:")  # type: ignore[arg-type]
        self._table_name = (
            table_name
            or os.getenv("CREWAI_LTM_DYNAMODB_TABLE", "crewai-ltm-memory")
        )
        self._region = region or os.getenv("CREWAI_LTM_DYNAMODB_REGION", "us-east-1")
        self._client = None

    def _get_client(self):
        if self._client is None:
            import boto3

            self._client = boto3.client("dynamodb", region_name=self._region)
        return self._client

    def save(self, key: str, value: Any, metadata: Optional[Dict] = None) -> None:
        """Save a memory entry to DynamoDB."""
        client = self._get_client()
        item = {
            "pk": {"S": key},
            "value": {"S": json.dumps(value) if not isinstance(value, str) else value},
        }
        if metadata:
            item["metadata"] = {"S": json.dumps(metadata)}
        client.put_item(TableName=self._table_name, Item=item)

    def load(self, key: str) -> Optional[Any]:
        """Load a memory entry from DynamoDB."""
        client = self._get_client()
        resp = client.get_item(
            TableName=self._table_name,
            Key={"pk": {"S": key}},
        )
        item = resp.get("Item")
        if not item:
            return None
        val = item.get("value", {}).get("S", "{}")
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val

    def delete(self, key: str) -> None:
        """Delete a memory entry."""
        client = self._get_client()
        client.delete_item(
            TableName=self._table_name,
            Key={"pk": {"S": key}},
        )


# ---------------------------------------------------------------------------
# RAG / Vector storage: Amazon OpenSearch Service
# ---------------------------------------------------------------------------


class RAGOpenSearchStorage(RAGStorage):
    """
    RAG storage using Amazon OpenSearch Service (vector search / k-NN).
    Use for Short-term and Entity memory in distributed deployments.

    Environment:
        OPENSEARCH_HOST - e.g. https://your-domain.us-east-1.es.amazonaws.com
        OPENSEARCH_REGION - AWS region for signing
        OPENSEARCH_INDEX_PREFIX - optional prefix for indices (default: crewai)
    """

    def __init__(
        self,
        type: str,
        allow_reset: bool = True,
        embedder_config: Optional[Dict] = None,
        crew: Optional[Any] = None,
        host: Optional[str] = None,
        region: Optional[str] = None,
        index_prefix: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(
            type=type,
            allow_reset=allow_reset,
            embedder_config=embedder_config,
            crew=crew,
            **kwargs,
        )
        self._host = host or os.getenv("OPENSEARCH_HOST")
        self._region = region or os.getenv("OPENSEARCH_REGION", "us-east-1")
        self._index_prefix = index_prefix or os.getenv("OPENSEARCH_INDEX_PREFIX", "crewai")
        self._index_name = f"{self._index_prefix}_{type.replace('-', '_')}"
        self._client = None

    def _get_client(self):
        if self._client is None:
            if not self._host:
                raise ValueError("OPENSEARCH_HOST env var or host param required for RAGOpenSearchStorage")
            from opensearchpy import OpenSearch, RequestsHttpConnection
            from requests_aws4auth import AWS4Auth

            host_clean = self._host.replace("https://", "").replace("http://", "").rstrip("/")
            credentials = os.environ.get("AWS_ACCESS_KEY_ID")
            auth = None
            if credentials:
                auth = AWS4Auth(
                    os.environ["AWS_ACCESS_KEY_ID"],
                    os.environ["AWS_SECRET_ACCESS_KEY"],
                    self._region,
                    "es",
                )
            self._client = OpenSearch(
                hosts=[{"host": host_clean, "port": 443}],
                http_auth=auth,
                use_ssl=True,
                verify_certs=True,
                connection_class=RequestsHttpConnection,
            )
        return self._client

    def _initialize_app(self) -> None:
        client = self._get_client()
        if not client.indices.exists(index=self._index_name):
            client.indices.create(
                index=self._index_name,
                body={
                    "settings": {"index.knn": True},
                    "mappings": {
                        "properties": {
                            "embedding": {"type": "knn_vector", "dimension": 1536},
                            "content": {"type": "text"},
                            "metadata": {"type": "object"},
                        }
                    },
                },
            )

    def search(
        self,
        query: str,
        limit: int = 3,
        filter: Optional[dict] = None,
        score_threshold: float = 0,
    ) -> List[Any]:
        """Vector similarity search in OpenSearch."""
        # Use CrewAI's embedder to get query vector
        query_embedding = self.embedder.embed_query(query)
        client = self._get_client()
        body = {
            "size": limit,
            "query": {
                "knn": {
                    "embedding": {"vector": query_embedding, "k": limit},
                }
            },
        }
        resp = client.search(index=self._index_name, body=body)
        results = []
        for hit in resp.get("hits", {}).get("hits", []):
            score = hit.get("_score", 0)
            if score >= score_threshold:
                results.append(
                    {
                        "id": hit["_id"],
                        "metadata": hit.get("_source", {}).get("metadata", {}),
                        "context": hit.get("_source", {}).get("content", ""),
                        "score": score,
                    }
                )
        return results

    def save(self, value: Any, metadata: Dict[str, Any]) -> None:
        """Save a document with embedding to OpenSearch."""
        embedding = self.embedder.embed_query(value) if isinstance(value, str) else self.embedder.embed_query(str(value))
        client = self._get_client()
        client.index(
            index=self._index_name,
            body={"content": value, "embedding": embedding, "metadata": metadata or {}},
        )

    def reset(self) -> None:
        if self.allow_reset:
            client = self._get_client()
            if client.indices.exists(index=self._index_name):
                client.indices.delete(index=self._index_name)
            self._initialize_app()


# ---------------------------------------------------------------------------
# RAG / Vector storage: Qdrant (self-hosted on AWS or Qdrant Cloud)
# ---------------------------------------------------------------------------


class RAGQdrantStorage(RAGStorage):
    """
    RAG storage using Qdrant (run on ECS/EC2 or use Qdrant Cloud).
    Simpler option than OpenSearch; follows CrewAI + Qdrant integration pattern.

    Environment:
        QDRANT_HOST - e.g. localhost or your-qdrant.aws.example.com
        QDRANT_PORT - default 6333
        QDRANT_API_KEY - optional, for Qdrant Cloud
    """

    def __init__(
        self,
        type: str,
        allow_reset: bool = True,
        embedder_config: Optional[Dict] = None,
        crew: Optional[Any] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
        api_key: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(
            type=type,
            allow_reset=allow_reset,
            embedder_config=embedder_config,
            crew=crew,
            **kwargs,
        )
        self._host = host or os.getenv("QDRANT_HOST", "localhost")
        self._port = port or int(os.getenv("QDRANT_PORT", "6333"))
        self._api_key = api_key or os.getenv("QDRANT_API_KEY")
        self._client = None

    def _initialize_app(self) -> None:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        kwargs: Dict[str, Any] = {"host": self._host, "port": self._port}
        if self._api_key:
            kwargs["api_key"] = self._api_key
        self._client = QdrantClient(**kwargs)
        if not self._client.collection_exists(self.type):
            self._client.create_collection(
                collection_name=self.type,
                vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
            )

    def search(
        self,
        query: str,
        limit: int = 3,
        filter: Optional[dict] = None,
        score_threshold: float = 0,
    ) -> List[Any]:
        query_vector = self.embedder.embed_query(query)
        results, _ = self._client.search(
            collection_name=self.type,
            query_vector=query_vector,
            limit=limit,
            score_threshold=score_threshold,
            query_filter=filter,
        )
        return [
            {
                "id": str(p.id),
                "metadata": (p.payload or {}).get("metadata", {}),
                "context": (p.payload or {}).get("content", ""),
                "score": p.score or 0,
            }
            for p in results
        ]

    def save(self, value: Any, metadata: Dict[str, Any]) -> None:
        import uuid

        content = value if isinstance(value, str) else str(value)
        embedding = self.embedder.embed_query(content)
        from qdrant_client.models import PointStruct

        self._client.upsert(
            collection_name=self.type,
            points=[
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=embedding,
                    payload={"content": content, "metadata": metadata or {}},
                )
            ],
        )

    def reset(self) -> None:
        if self.allow_reset and self._client.collection_exists(self.type):
            self._client.delete_collection(self.type)
        self._initialize_app()
