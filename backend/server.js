import express from "express";
import cors from "cors";
import sqlite3 from "sqlite3";
import bcrypt from "bcrypt";
import { loadBERT } from "./bertSentiment.js";

const app = express();
const PORT = 5050;

app.use(cors());
app.use(express.json());

/* ================= DATABASE ================= */

const userDB = new sqlite3.Database("./users.db", err => {
  if (err) console.error(err.message);
  else console.log("✅ Connected to users.db");
});

const db = new sqlite3.Database("./dataset/food_reviews.db", err => {
  if (err) console.error(err.message);
  else console.log("✅ Connected to food_reviews.db");
});

/* ================= BERT LOAD ================= */

let bertModel = null;

(async () => {
  try {
    console.log("⏳ Loading BERT model...");
    bertModel = await loadBERT();
    console.log("✅ BERT model loaded");
  } catch (err) {
    console.error("❌ BERT failed:", err.message);
  }
})();

/* ================= HELPERS ================= */
function normalizeLocation(loc) {
  if (!loc) return null;

  loc = loc.toLowerCase().trim();

  if (loc.includes("forum")) return "Forum Mall (Mangalore)";
  if (loc.includes("city")) return "City Centre (Mangalore)";
  if (loc.includes("bejai")) return "Bejai Mangalore";

  return loc; // 🔥 fallback instead of null
}
function parseDate(dateStr) {
  if (!dateStr) return null;

  // already in ISO
  if (dateStr.includes("-")) {
    return new Date(dateStr);
  }

  // DD/MM/YYYY
  if (dateStr.includes("/")) {
    const [day, month, year] = dateStr.split("/");
    return new Date(`${year}-${month}-${day}`);
  }

  return new Date(dateStr);
}
function isWithinPeriod(dateStr, period) {
  const d = parseDate(dateStr);
  if (!d || isNaN(d)) return false;

  const now = new Date();
  const diffDays = (now - d) / (1000 * 60 * 60 * 24);
  if (diffDays < 0) return true;

  if (period === "week") return diffDays <= 7;
  if (period === "month") return diffDays <= 30;
  if (period === "year") return diffDays <= 365;

  return true;
}
app.get("/restaurants", (req, res) => {
  res.json({
    success: true,
    data: [
      { id: "all", location: "All Locations" },
      { id: "Forum Mall (Mangalore)", location: "Forum Mall (Mangalore)" },
      { id: "City Centre (Mangalore)", location: "City Centre (Mangalore)" },
      { id: "Bejai Mangalore", location: "Bejai Mangalore" }
    ]
  });
});
/* ================= AUTH ================= */

// REGISTER
app.post("/register", async (req, res) => {
  const { email, password } = req.body;

  if (!email || !password) {
    return res.json({ success: false, message: "Missing fields" });
  }

  const hashedPassword = await bcrypt.hash(password, 12);

  userDB.run(
    "INSERT INTO users (email,password) VALUES (?,?)",
    [email, hashedPassword],
    err => {
      if (err) return res.json({ success: false });
      res.json({ success: true });
    }
  );
});

// LOGIN
app.post("/login", (req, res) => {
  const { email, password } = req.body;

  userDB.get(
    "SELECT * FROM users WHERE email=?",
    [email],
    async (err, row) => {
      if (!row) return res.json({ success: false });

      const match = await bcrypt.compare(password, row.password);
      res.json({ success: match });
    }
  );
});
async function analyzeSentiment(text, rating) {
  try {
    if (bertModel && text) {
      const out = await bertModel(text);

      return {
        sentiment: out[0].label.toLowerCase(),
        confidence: out[0].score
      };
    }
  } catch (err) {
    console.warn("⚠️ BERT failed:", err.message);
  }

  // fallback
  return {
    sentiment: rating >= 3 ? "positive" : "negative",
    confidence: null
  };
}
/* ================= DASHBOARD ================= */
app.get("/dashboard", async (req, res) => {
  const { restaurant: location, period } = req.query;

  db.all("SELECT * FROM reviews", [], async (err, rows = []) => {
    if (err) return res.status(500).json({ error: err.message });

    try {
      const filtered = rows.filter(r => {
        const loc = normalizeLocation(r.outlet_loc);
        if (!loc) return false;

        if (
          location &&
          location !== "all" &&
          location !== "All Locations" &&
          loc !== location
        ) return false;

        if (!isWithinPeriod(r.review_date, period)) return false;

        return true;
      });

      const totalReviews = filtered.length;

      const avgRating =
        totalReviews > 0
          ? filtered.reduce((s, r) => s + Number(r.rating || 0), 0) / totalReviews
          : 0;

     let positive = 0;
let negative = 0;
let promoters = 0;
let detractors = 0;
let passives = 0;

for (let r of filtered) {
  const rating = Number(r.rating || 0);

  if (rating >= 4) positive++;
  else if (rating <= 2) negative++;

  if (rating >= 4) promoters++;
  else if (rating === 3) passives++;
  else detractors++;
}

// NPS
const nps =
  totalReviews > 0
    ? Math.round(((promoters - detractors) / totalReviews) * 100)
    : 0;

// Waste Risk (better logic)
const wasteRisk =
  totalReviews > 0
    ? Math.round(((detractors + passives * 0.5) / totalReviews) * 100)
    : 0;
      // ✅ Recent Reviews (last 5)
      const recentReviews = filtered
        .sort((a, b) => new Date(b.review_date) - new Date(a.review_date))
        .slice(0, 5)
        .map(r => ({
          restaurant_name: normalizeLocation(r.outlet_loc),
          rating: Number(r.rating),
          comment: r.review_text,
          date: r.review_date,
          sentiment: r.rating >= 4 ? "positive" : "negative"
        }));

      res.json({
        totalReviews,
        avgRating: Number(avgRating.toFixed(1)),
        sentimentCounts: {
          positive,
          negative
        },
        npsData: {
          score: nps
        },
        wasteRisk,
        recentReviews
      });

    } catch (e) {
      res.status(500).json({ error: "Server crash" });
    }
  });
});
/* ================= CHARTS ================= */

// Ratings by outlet
app.get("/charts/ratings-by-outlet", (req, res) => {
  const { period } = req.query;

  const sql = `SELECT outlet_loc, rating, review_date FROM reviews`;

  db.all(sql, [], (err, rows) => {
    if (err) return res.status(500).json({ error: err.message });

    const locationRatings = {};

    rows.forEach(r => {
      if (!isWithinPeriod(r.review_date, period)) return;

      const loc = normalizeLocation(r.outlet_loc);
      if (!loc) return;

      if (!locationRatings[loc]) {
        locationRatings[loc] = { sum: 0, count: 0 };
      }

      locationRatings[loc].sum += r.rating;
      locationRatings[loc].count += 1;
    });

    const result = Object.keys(locationRatings).map(loc => ({
      location: loc,
      avgRating:
        locationRatings[loc].count > 0
          ? locationRatings[loc].sum / locationRatings[loc].count
          : 0
    }));

    res.json(result);
  });
});
// Reviews trend
app.get("/charts/reviews-trend", (req, res) => {
  const { restaurant, period = "year" } = req.query;

  db.all("SELECT * FROM reviews", [], (err, rows = []) => {
    if (err) return res.status(500).json(err);

    const trend = {};

    rows.forEach(r => {
      const loc = normalizeLocation(r.outlet_loc);
      if (!loc) return;

      if (
        restaurant &&
        restaurant !== "all" &&
        loc !== restaurant
      ) return;

      if (!isWithinPeriod(r.review_date, period)) return;

      const d = new Date(r.review_date);
      if (isNaN(d)) return;

      let label;

      if (period === "week") {
        label = d.toISOString().split("T")[0]; // daily
      } else if (period === "month") {
        label = `${d.getFullYear()}-${d.getMonth() + 1}`;
      } else {
        label = `${d.getFullYear()}`;
      }

      trend[label] = (trend[label] || 0) + 1;
    });

    res.json(
      Object.entries(trend).map(([label, count]) => ({
        label,
        count
      }))
    );
  });
});
// Keywords
app.get("/keywords", (req, res) => {
  db.all("SELECT review_text FROM reviews", [], (err, rows) => {
    if (err) return res.status(500).json(err);

    const freq = {};

    rows.forEach(r => {
      const text = r.review_text || "";

      text.toLowerCase().split(/\W+/).forEach(word => {
        if (word.length > 3) {
          freq[word] = (freq[word] || 0) + 1;
        }
      });
    });

    res.json(
      Object.entries(freq)
        .map(([word, count]) => ({ word, count }))
        .sort((a, b) => b.count - a.count)
        .slice(0, 20)
    );
  });
});
/* ================= START ================= */

// app.listen(PORT, () => {
//   console.log(`🚀 Server running on http://localhost:${PORT}`);
// });
app.listen(PORT, "0.0.0.0", () => {
  console.log(`🚀 Server running on http://0.0.0.0:${PORT}`);
});