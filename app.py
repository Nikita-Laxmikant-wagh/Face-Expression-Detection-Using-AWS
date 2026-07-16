import os
import time
from decimal import Decimal
from flask import Flask, request, jsonify, render_template
import boto3
from botocore.exceptions import ClientError

# -----------------------------
# Configuration
# -----------------------------
BUCKET_NAME = "face-expression-demo"
TABLE_NAME = "FaceDetection"
REGION = "ap-south-1"

# -----------------------------
# AWS Clients
# -----------------------------
s3 = boto3.client("s3", region_name=REGION)
dynamodb = boto3.resource("dynamodb", region_name=REGION)
table = dynamodb.Table(TABLE_NAME)

# -----------------------------
# Flask Application Setup
# -----------------------------
app = Flask(__name__)
try:
    from flask_cors import CORS
    CORS(app)
except ImportError:
    pass

def convert_decimals(obj):
    """Recursively convert Decimal instances to float/int for JSON serialization."""
    if isinstance(obj, list):
        return [convert_decimals(i) for i in obj]
    elif isinstance(obj, dict):
        return {k: convert_decimals(v) for k, v in obj.items()}
    elif isinstance(obj, Decimal):
        if obj % 1 == 0:
            return int(obj)
        else:
            return float(obj)
    return obj

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/upload", methods=["POST"])
def upload_image():
    if "file" not in request.files:
        return jsonify({"status": "error", "message": "No file uploaded in request"}), 400
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"status": "error", "message": "No selected filename"}), 400

    filename = file.filename

    try:
        file.seek(0)
        content_type = file.content_type or "image/jpeg"
        
        s3.upload_fileobj(
            file,
            BUCKET_NAME,
            filename,
            ExtraArgs={
                "ContentType": content_type
            }
        )

        s3.head_object(
            Bucket=BUCKET_NAME,
            Key=filename
        )

        return jsonify({
            "status": "success",
            "filename": filename,
            "message": f"Image uploaded successfully and verified in S3 bucket ({BUCKET_NAME})"
        }), 200

    except ClientError as e:
        error_msg = e.response.get("Error", {}).get("Message", str(e))
        return jsonify({"status": "error", "message": f"AWS S3 Error: {error_msg}"}), 500
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/api/status/<filename>", methods=["GET"])
def get_status(filename):
    try:
        response = table.get_item(
            Key={
                "image_name": filename
            }
        )

        if "Item" in response:
            item = convert_decimals(response["Item"])
            return jsonify({
                "status": "completed",
                "item": item
            }), 200
        else:
            return jsonify({
                "status": "processing",
                "message": "AI inference and DynamoDB indexing in progress..."
            }), 200

    except ClientError as e:
        error_msg = e.response.get("Error", {}).get("Message", str(e))
        return jsonify({"status": "error", "message": f"DynamoDB Error: {error_msg}"}), 500
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
