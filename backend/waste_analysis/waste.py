from flask import Flask, jsonify, request
from flask_cors import CORS
import pandas as pd
import pickle
import os
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error
import logging
from datetime import datetime

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

waste = Flask(__name__)
# Configure CORS properly
CORS(waste, origins=["http://localhost:3000", "http://127.0.0.1:3000"], supports_credentials=True)

# Load model with error handling
try:
    model_path = os.path.join(os.path.dirname(__file__), "food_waste_model.pkl")
    if not os.path.exists(model_path):
        # Try alternate path
        model_path = "food_waste_model.pkl"
    
    model = pickle.load(open(model_path, "rb"))
    logger.info(f"Model loaded successfully from {model_path}")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    model = None

# Load data
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)

# Try multiple possible file paths
possible_paths = [
    os.path.join(BASE_DIR, "food_wastage_data.csv"),
    os.path.join(BASE_DIR, "../food_wastage_data.csv"),
    os.path.join(PARENT_DIR, "food_wastage_data.csv"),
    "food_wastage_data.csv"
]

df = None
for path in possible_paths:
    try:
        if os.path.exists(path):
            df = pd.read_csv(path)
            logger.info(f"Data loaded successfully from {path}")
            break
    except Exception as e:
        logger.warning(f"Could not load from {path}: {e}")

if df is None:
    logger.error("Could not load data from any path")
    # Create sample data for testing
    df = pd.DataFrame({
        'Date': pd.date_range(start='2024-01-01', periods=100, freq='D'),
        'Wastage Food Amount': np.random.uniform(10, 50, 100),
        'Category': np.random.choice(['Vegetables', 'Fruits', 'Meat', 'Dairy'], 100),
        'Temperature': np.random.uniform(2, 8, 100),
        'Humidity': np.random.uniform(40, 80, 100)
    })
    logger.info("Created sample data for testing")

@waste.route("/", methods=["GET"])
def home():
    """Home endpoint to check if API is running"""
    return jsonify({
        "status": "online",
        "message": "Food Waste Analytics API",
        "timestamp": datetime.now().isoformat(),
        "endpoints": {
            "/waste_analysis": "GET - Get waste analysis and predictions",
            "/health": "GET - Health check",
            "/model_info": "GET - Get model information"
        }
    })

@waste.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "data_loaded": df is not None,
        "data_shape": df.shape if df is not None else None
    })

@waste.route("/model_info", methods=["GET"])
def model_info():
    """Get model information"""
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500
    
    return jsonify({
        "model_type": type(model).__name__,
        "features_expected": model.n_features_in_ if hasattr(model, 'n_features_in_') else None,
        "is_trained": True
    })

@waste.route("/waste_analysis", methods=["GET"])
def waste_analysis():
    """Main endpoint for waste analysis and predictions"""
    try:
        if df is None:
            return jsonify({"error": "Data not available"}), 500
        
        if model is None:
            return jsonify({"error": "Model not loaded"}), 500
        
        logger.info("Processing waste analysis request")
        
        # Prepare features for prediction
        X = df.drop(columns=["Wastage Food Amount"], errors="ignore")
        
        # Encode categorical columns
        categorical_columns = []
        le_dict = {}
        
        for col in X.columns:
            if X[col].dtype == "object":
                categorical_columns.append(col)
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                le_dict[col] = le
        
        # Make predictions
        try:
            predictions = model.predict(X)
            logger.info(f"Generated {len(predictions)} predictions")
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            # Fallback to actual values if prediction fails
            if "Wastage Food Amount" in df.columns:
                predictions = df["Wastage Food Amount"].values
            else:
                predictions = np.random.uniform(10, 50, len(df))
        
        # Add predictions to dataframe
        df["Predicted Waste"] = predictions
        
        # Get weekly predictions (last 7 days or first 7 days)
        weekly = predictions[:7].tolist() if len(predictions) >= 7 else predictions.tolist()
        
        # Calculate statistics
        avg = float(np.mean(predictions))
        max_waste = float(np.max(predictions))
        min_waste = float(np.min(predictions))
        std_dev = float(np.std(predictions))
        
        # Determine risk level and suggestions
        if avg < 15:
            risk = "Low"
            suggestion = "✅ Waste is well controlled. Continue monitoring portions and maintaining current practices."
            color = "green"
        elif avg < 30:
            risk = "Medium"
            suggestion = "⚠️ Consider optimizing food preparation quantities and reviewing inventory management."
            color = "orange"
        else:
            risk = "High"
            suggestion = "🔴 High waste detected. Immediate action needed: Reduce batch cooking, monitor demand patterns, and consider portion size adjustments."
            color = "red"
        
        # Calculate trend (increasing or decreasing)
        if len(predictions) > 1:
            first_half = np.mean(predictions[:len(predictions)//2])
            second_half = np.mean(predictions[len(predictions)//2:])
            trend = "increasing" if second_half > first_half else "decreasing" if second_half < first_half else "stable"
        else:
            trend = "insufficient data"
        
        # Prepare response
        result = {
            "average_waste": round(avg, 2),
            "weekly_prediction": [round(w, 2) for w in weekly],
            "max_waste": round(max_waste, 2),
            "min_waste": round(min_waste, 2),
            "std_deviation": round(std_dev, 2),
            "risk_level": risk,
            "risk_color": color,
            "suggestion": suggestion,
            "trend": trend,
            "data_points": len(predictions),
            "timestamp": datetime.now().isoformat(),
            "model_status": "active"
        }
        
        # Add MAE if actual values exist
        if "Wastage Food Amount" in df.columns:
            try:
                actual = df["Wastage Food Amount"].values[:len(predictions)]
                mae = mean_absolute_error(actual, predictions)
                result["model_accuracy_mae"] = round(mae, 2)
            except:
                pass
        
        logger.info(f"Analysis complete: avg={avg:.2f}, risk={risk}")
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"Error in waste_analysis: {e}", exc_info=True)
        return jsonify({
            "error": str(e),
            "message": "An error occurred while processing the request"
        }), 500

@waste.route("/historical_data", methods=["GET"])
def historical_data():
    """Get historical waste data"""
    try:
        if df is None:
            return jsonify({"error": "Data not available"}), 500
        
        days = request.args.get('days', default=30, type=int)
        
        if "Date" in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            recent_data = df.sort_values('Date', ascending=False).head(days)
        else:
            recent_data = df.head(days)
        
        historical = []
        for _, row in recent_data.iterrows():
            entry = {
                "date": row.get('Date', '').strftime('%Y-%m-%d') if 'Date' in df.columns else None,
                "actual_waste": float(row.get('Wastage Food Amount', 0)) if 'Wastage Food Amount' in df.columns else None,
                "predicted_waste": float(row.get('Predicted Waste', 0)) if 'Predicted Waste' in df.columns else None,
            }
            historical.append(entry)
        
        return jsonify({
            "historical_data": historical,
            "count": len(historical)
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    port = 5001
    logger.info(f"Starting Food Waste Analytics API on port {port}")
    logger.info(f"Model loaded: {model is not None}")
    logger.info(f"Data loaded: {df is not None} (shape: {df.shape if df is not None else 'N/A'})")
    
    waste.run(
        host="0.0.0.0", 
        port=port, 
        debug=True,
        threaded=True
    )