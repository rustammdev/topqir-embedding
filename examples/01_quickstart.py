from topqir import SearchIndex, Topqir

documents = [
    "Toshkent metrosi 1977-yilda ochilgan va Markaziy Osiyodagi birinchi metro hisoblanadi.",
    "Samarqand Amir Temur davrida saltanat poytaxti bo'lgan.",
    "Orol dengizi XX asrning ikkinchi yarmida keskin qurib bordi.",
    "Paxta O'zbekiston qishloq xo'jaligining asosiy ekinlaridan biridir.",
]

model = Topqir()
index = SearchIndex.build(model, documents)

for query in ["Тошкент метроси қачон очилган?", "temur poytaxti qaysi shahar", "orol nega quridi"]:
    best = index.search(query, k=1)[0]
    print(f"{query}\n  {best.score:.3f}  {best.text}\n")
