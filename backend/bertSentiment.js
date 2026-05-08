import { pipeline, env } from "@xenova/transformers";
import path from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// ✅ IMPORTANT FIX
env.allowRemoteModels = false;
env.localModelPath = __dirname;   // NOT bert_onnx_model

let classifier = null;

export async function loadBERT() {
  if (classifier) return classifier;

  try {
    console.log("⏳ Loading BERT ONNX model...");

    classifier = await pipeline(
      "sentiment-analysis",
      "bert_onnx_model"   
    );

    console.log("✅ BERT ONNX loaded successfully");
  } catch (err) {
    console.error("❌ BERT load failed:", err.message);
    classifier = null;
  }

  return classifier;
}