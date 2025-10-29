import express from "express";
import axios from "axios";
import cors from "cors";
import dotenv from "dotenv";

// Load environment variables
dotenv.config();

const app = express();
app.use(express.json());
app.use(cors());

// Read from .env
const FLASK_API = process.env.FLASK_API;
const PORT = process.env.PORT || 5001;

app.get("/", (req, res) => {
  res.json({ message: "Node.js backend is running" });
});

app.post("/api/predict/diabetes", async (req, res) => {
  try {
    const response = await axios.post(`${FLASK_API}/predict/diabetes`, req.body);
    res.json(response.data);
  } catch (error) {
    console.error(error.message);
    res.status(500).json({ error: "Error connecting to Flask API" });
  }
});

app.post("/api/predict/heart", async (req, res) => {
  try {
    const response = await axios.post(`${FLASK_API}/predict/heart`, req.body);
    res.json(response.data);
  } catch (error) {
    console.error(error.message);
    res.status(500).json({ error: "Error connecting to Flask API" });
  }
});

app.post("/api/predict/parkinson", async (req, res) => {
  try {
    const response = await axios.post(`${FLASK_API}/predict/parkinson`, req.body);
    res.json(response.data);
  } catch (error) {
    console.error(error.message);
    res.status(500).json({ error: "Error connecting to Flask API" });
  }
});

app.listen(PORT, () => console.log(`✅ Node server running on http://localhost:${PORT}`));
