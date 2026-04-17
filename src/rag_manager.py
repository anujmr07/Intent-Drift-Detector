import chromadb
from src.embeddings import EmbeddingModel

# Dummy placement documents to populate our "Knowledge Base"
DUMMY_DOCUMENTS = [
    {"text": "Placement Rulebook 2026: The eligibility criteria for most MNCs requires a CGPA above 7.0 and no active backlogs. Startup requirements often prioritize skill over CGPA. The job is onsite for most companies.", "metadata": {"intent_category": "information"}},
    {"text": "Placement Process: The typical rounds include an Aptitude Test, a Coding Assessment, a Technical Interview, and an HR Interview.", "metadata": {"intent_category": "information"}},
    {"text": "Salary Statistics 2025: MNCs offered an average CTC of 12 LPA. Startups offered an average of 14 LPA but mostly in Metro cities. Product roles generally pay more than Service roles.", "metadata": {"intent_category": "comparison"}},
    {"text": "Career Paths: Developer roles (SDE) focus extensively on system design and coding. Analyst roles require SQL, Data visualization, and business understanding.", "metadata": {"intent_category": "comparison"}},
    {"text": "Alumni Advice: Handling Rejection. 'I failed 15 interviews before cracking my dream company. Rejection is redirection. Do not get stressed, analyze where you lack and keep practicing.'", "metadata": {"intent_category": "complaint"}},
    {"text": "Mental Health Support: Placements are stressful. The university offers free psychological counseling. Remember that your first job does not define your entire career.", "metadata": {"intent_category": "complaint"}}
]

class RagManager:
    def __init__(self, db_path="local_chroma"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection_name = "placement_knowledge"
        
        # Make a single reusable embedding model reference
        self.embedder = EmbeddingModel()
        
        # Check if collection exists implicitly by getting it, if not catch and create
        try:
            self.collection = self.client.get_collection(self.collection_name)
        except Exception:
            self.collection = self.client.create_collection(self.collection_name)
            self._ingest_dummy_data()

    def _ingest_dummy_data(self):
        """Pre-loads the database with dummy placement documents."""
        texts = [doc["text"] for doc in DUMMY_DOCUMENTS]
        metadatas = [doc["metadata"] for doc in DUMMY_DOCUMENTS]
        ids = [f"doc_{i}" for i in range(len(DUMMY_DOCUMENTS))]
        
        # Encode with existing all-MiniLM-L6-v2 to save memory
        embeddings_tensor = self.embedder.encode(texts)
        embeddings = embeddings_tensor.tolist() 
        
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )

    def search(self, query: str, intent_filter: str = None, top_k: int = 1) -> str:
        """
        Retrieve relevant context. If intent_filter matches one of our
        buckets, we restrict the search. Otherwise we search across all.
        """
        query_embedding = self.embedder.encode(query).tolist()
        
        # Apply metadata filtering if the intent warrants it
        where_clause = None
        if intent_filter in ["information", "comparison", "complaint"]:
            where_clause = {"intent_category": intent_filter}
            
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_clause
        )
        
        # If nothing found, return a fallback string
        if not results["documents"] or not results["documents"][0]:
            return "No specific database context found."
            
        return " ".join(results["documents"][0])
