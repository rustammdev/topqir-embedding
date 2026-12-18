import { pipeline } from "@huggingface/transformers";

const embed = await pipeline("feature-extraction", "rustam1221/topqir-uzbek-embedding", {
  dtype: "q8",
  revision: "v1.1.1",
});

const documents = [
  "Toshkent metrosi 1977-yilda ochilgan va Markaziy Osiyodagi birinchi metro hisoblanadi.",
  "Samarqand Amir Temur davrida saltanat poytaxti bo'lgan.",
];
const query = "Тошкент метроси қачон очилган?";

const vectors = (await embed([query, ...documents], { pooling: "mean", normalize: true })).tolist();
const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);

documents.forEach((text, i) => console.log(dot(vectors[0], vectors[i + 1]).toFixed(3), text));
