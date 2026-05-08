import { pipeline, env } from "@xenova/transformers";
import path from "path";
import { fileURLToPath } from "url";

// Fix __dirname (ES module)
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// ✅ Correct configuration
env.allowRemoteModels = false;

// 🔑 POINT TO PARENT DIRECTORY ONLY
env.localModelPath = __dirname;

async function testBERT() {
  console.log("🧠 Loading BERT ONNX model...");

  // 🔑 ONLY folder name, NOT path
  const classifier = await pipeline(
    "sentiment-analysis",
    "bert_onnx_model"
  );

  console.log("✅ BERT loaded successfully");

  const result = await classifier(
    "Food was delicious but service was slow"
  );

  console.log(result);
}

testBERT().catch(err => {
  console.error("❌ BERT load failed:", err.message);
});
