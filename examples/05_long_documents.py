from topqir import SearchIndex, Topqir, chunk

article = (
    "Toshkent metrosi Markaziy Osiyodagi birinchi metro bo'lib, 1977-yil 6-noyabrda ochilgan. "
    "Birinchi yo'nalish Chilonzor liniyasi bo'lib, u to'qqizta bekatdan iborat edi. "
    "Metro bekatlari o'zining bezaklari bilan mashhur: har bir bekat alohida me'moriy loyiha asosida qurilgan. "
    "Kosmonavtlar bekati koinot mavzusiga bag'ishlangan, Alisher Navoiy bekati esa shoir asarlari asosida bezatilgan. "
    "1984-yilda O'zbekiston liniyasi, 2001-yilda Yunusobod liniyasi ishga tushdi. "
    "2020-yilda yer usti halqa yo'li ochildi va metro tarmog'i sezilarli darajada kengaydi. "
    "Bugungi kunda metro har kuni yuz minglab yo'lovchilarga xizmat ko'rsatadi. "
    "Yo'l haqi naqd pul, bank kartasi yoki transport kartasi orqali to'lanadi."
)

chunks = chunk(article, words=30, overlap=8)
index = SearchIndex.build(Topqir(), chunks)

print(f"{len(article.split())} words -> {len(chunks)} chunks\n")
for hit in index.search("Yunusobod liniyasi qachon ochilgan?", k=2):
    print(f"{hit.score:.3f}  chunk {hit.position}: {hit.text}\n")
