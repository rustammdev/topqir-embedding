from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from topqir import Topqir

COLLECTION = "uzbek_docs"

documents = [
    "Toshkent metrosi 1977-yilda ochilgan va Markaziy Osiyodagi birinchi metro hisoblanadi.",
    "Samarqand Amir Temur davrida saltanat poytaxti bo'lgan.",
    "Orol dengizi XX asrning ikkinchi yarmida keskin qurib bordi.",
    "Paxta O'zbekiston qishloq xo'jaligining asosiy ekinlaridan biridir.",
]

model = Topqir()
client = QdrantClient(":memory:")
client.create_collection(COLLECTION, vectors_config=VectorParams(size=model.dimensions, distance=Distance.COSINE))
client.upsert(
    COLLECTION,
    points=[
        PointStruct(id=position, vector=vector.tolist(), payload={"text": text})
        for position, (text, vector) in enumerate(zip(documents, model.encode(documents), strict=True))
    ],
)

question = "Амир Темур пойтахти қаерда бўлган?"
found = client.query_points(COLLECTION, query=model.encode(question).tolist(), limit=2).points
context = "\n".join(f"- {point.payload['text']}" for point in found)

prompt = f"Quyidagi matnlarga tayanib savolga javob bering.\n\nMatnlar:\n{context}\n\nSavol: {question}"
print(prompt)
