from fastapi import FastAPI, UploadFile, File, Request, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import pandas as pd
import os
import tempfile
import uuid
import logging
import traceback
import torch
import gc
import numpy as np

# Setup logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI()

# Mount static files
app.mount("/static", StaticFiles(directory="app/static"), name="static")

# Setup templates
templates = Jinja2Templates(directory="app/templates")

# GL account mapping
gl_categories = {
    54820: "Personal Expenses on Bus. CC",
    61100: "Marketing",
    61110: "Hotel Charges",
    61120: "Airfares",
    61130: "Taxi Fares",
    61131: "Car Rental Charges & Parking",
    61133: "Train fares",
    61200: "Entertainment and PR",
    61215: "Meals",
    63100: "Gasoline and Motor Oil",
    64100: "Software",
    64101: "Hardware",
    64200: "Consultant Services",
    64210: "Consultant Svcs not deducted",
    65505: "Accounting & Legal Services",
    65600: "Office Supplies",
    65700: "Phone and Fax",
    67500: "Other Costs of Operations",
    80100: "Credit Card Interest and Fees"
}

# Global variables for model and tokenizer
model = None
tokenizer = None

def load_model():
    """Load model and tokenizer from the local directory."""
    global model, tokenizer
    try:
        logger.info("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained("./fine_tuned_model_roberta")
        logger.info("Tokenizer loaded successfully.")

        logger.info("Loading model...")
        model = AutoModelForSequenceClassification.from_pretrained(
            "./fine_tuned_model_roberta",
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
        logger.info("Model loaded successfully.")

        # Log model's label2id and id2label if available
        if hasattr(model.config, 'id2label'):
            logger.info(f"Model id2label: {model.config.id2label}")
        if hasattr(model.config, 'label2id'):
            logger.info(f"Model label2id: {model.config.label2id}")

        # Force garbage collection to free up memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        logger.error(f"Error loading model or tokenizer: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise

@app.on_event("startup")
async def startup_event():
    """Load the model when the application starts."""
    try:
        load_model()
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")

def softmax(x):
    """Compute softmax values for each set of scores in x."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)

# Function to make predictions
def predict(text):
    inputs = tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.logits

# Combine relevant columns into a single text input
def combine_text(row):
    text_parts = [
        str(row.get('Description', '')),
        f"Amount: {row.get('Amount', '')}",
        str(row.get('Extended Details', '')),
        str(row.get('Appears On Your Statement As', '')),
        str(row.get('Address', '')),
        str(row.get('City/State', '')),
        str(row.get('Zip Code', '')),
        str(row.get('Country', '')),
        str(row.get('CC Name', ''))
    ]
    text_parts = [part for part in text_parts if str(part).lower() != 'nan']
    return ' '.join(text_parts)

# Function to get predictions and explanations
def get_predictions_and_explanations(text):
    result = predict(text)
    logits = result[0].numpy()  # Convert to numpy array

    # Apply softmax to get probabilities
    probabilities = softmax(logits)

    # Get top 2 predictions
    top2_indices = np.argsort(probabilities)[::-1][:2]
    top2_scores = probabilities[top2_indices]

    top_prediction_idx = top2_indices[0]
    top_score = top2_scores[0]

    logger.debug(f"Predicted index: {top_prediction_idx}, Probability: {top_score}")

    # Check if the model has id2label mapping
    if hasattr(model.config, 'id2label'):
        predicted_label = model.config.id2label.get(top_prediction_idx, str(top_prediction_idx))
        logger.debug(f"Predicted label from id2label: {predicted_label}")
        try:
            predicted_gl = int(predicted_label)
        except ValueError:
            predicted_gl = top_prediction_idx
            logger.debug(f"Could not convert predicted label to int, using index: {predicted_gl}")
    else:
        predicted_gl = top_prediction_idx
        logger.debug(f"No id2label mapping, using index: {predicted_gl}")

    predicted_category = gl_categories.get(predicted_gl, "Unknown")
    logger.debug(f"Predicted GL: {predicted_gl}, Category: {predicted_category}")

    if len(top2_indices) > 1:
        alternative_prediction_idx = top2_indices[1]
        alternative_score = top2_scores[1]

        if hasattr(model.config, 'id2label'):
            alternative_label = model.config.id2label.get(alternative_prediction_idx, str(alternative_prediction_idx))
            try:
                alternative_gl = int(alternative_label)
            except ValueError:
                alternative_gl = alternative_prediction_idx
        else:
            alternative_gl = alternative_prediction_idx
        alternative_category = gl_categories.get(alternative_gl, "Unknown")
    else:
        alternative_gl = None
        alternative_category = None
        alternative_score = None

    explanation = f"The model classified this as '{predicted_category}' with a confidence of {top_score:.2f} based on the provided description and details."

    return predicted_gl, predicted_category, float(top_score), alternative_gl, alternative_category, float(alternative_score) if alternative_score is not None else None, explanation

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload", response_class=HTMLResponse)
async def upload_file(request: Request, file: UploadFile = File(...)):
    # Save the uploaded file temporarily
    temp_file_path = os.path.join(tempfile.gettempdir(), file.filename)
    with open(temp_file_path, "wb") as buffer:
        buffer.write(await file.read())

    return templates.TemplateResponse("index.html", {"request": request, "file_uploaded": True, "file_path": temp_file_path})

@app.post("/predict", response_class=HTMLResponse)
async def predict_file(request: Request, file_path: str = Form(...)):
    try:
        # Load the Excel file
        data = pd.read_excel(file_path)

        # Apply the combine_text function
        data['Combined_Text'] = data.apply(combine_text, axis=1)

        # Apply the prediction function to the first row for debugging
        first_row_text = data['Combined_Text'].iloc[0]
        logger.debug(f"First row text: {first_row_text}")
        first_prediction = get_predictions_and_explanations(first_row_text)
        logger.debug(f"First prediction: {first_prediction}")

        # Apply the prediction function to all rows
        predictions = data['Combined_Text'].apply(get_predictions_and_explanations)

        # Convert the list of tuples to a DataFrame
        predictions_df = pd.DataFrame(predictions.tolist(), columns=[
            'Predicted_GL_Account',
            'Predicted_Category',
            'Score',
            'Alternative_GL_Account',
            'Alternative_Category',
            'Alternative_Score',
            'Explanation'
        ])

        # Concatenate the predictions DataFrame with the original DataFrame
        data = pd.concat([data, predictions_df], axis=1)

        # Save the updated DataFrame to a new Excel file
        output_file = os.path.join(tempfile.gettempdir(), f"expenses_with_predictions_{uuid.uuid4()}.xlsx")
        data.to_excel(output_file, index=False)

        return templates.TemplateResponse("download.html", {"request": request, "output_file": output_file})
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Error during prediction: {e}")

@app.get("/download/{file_path:path}", response_class=FileResponse)
async def download_file(file_path: str):
    return FileResponse(file_path, filename=os.path.basename(file_path))

@app.post("/back", response_class=HTMLResponse)
async def back(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})



# from fastapi import FastAPI, UploadFile, File, Request, Form, HTTPException
# from fastapi.responses import HTMLResponse, FileResponse
# from fastapi.staticfiles import StaticFiles
# from fastapi.templating import Jinja2Templates
# from transformers import AutoModelForSequenceClassification, AutoTokenizer
# import pandas as pd
# import os
# import tempfile
# import uuid
# import logging
# import traceback
# import torch
# import gc

# # Setup logging
# logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# logger = logging.getLogger(__name__)

# app = FastAPI()

# # Mount static files
# app.mount("/static", StaticFiles(directory="app/static"), name="static")

# # Setup templates
# templates = Jinja2Templates(directory="app/templates")

# # GL account mapping
# gl_categories = {
#     54820: "Personal Expenses on Bus. CC",
#     61100: "Marketing",
#     61110: "Hotel Charges",
#     61120: "Airfares",
#     61130: "Taxi Fares",
#     61131: "Car Rental Charges & Parking",
#     61133: "Train fares",
#     61200: "Entertainment and PR",
#     61215: "Meals",
#     63100: "Gasoline and Motor Oil",
#     64100: "Software",
#     64101: "Hardware",
#     64200: "Consultant Services",
#     64210: "Consultant Svcs not deducted",
#     65505: "Accounting & Legal Services",
#     65600: "Office Supplies",
#     65700: "Phone and Fax",
#     67500: "Other Costs of Operations",
#     80100: "Credit Card Interest and Fees"
# }

# # Global variables for model and tokenizer
# model = None
# tokenizer = None

# def load_model():
#     """Load model and tokenizer from the local directory."""
#     global model, tokenizer
#     try:
#         logger.info("Loading tokenizer...")
#         tokenizer = AutoTokenizer.from_pretrained("./fine_tuned_model_roberta")
#         logger.info("Tokenizer loaded successfully.")

#         logger.info("Loading model...")
#         model = AutoModelForSequenceClassification.from_pretrained(
#             "./fine_tuned_model_roberta",
#             torch_dtype=torch.float16,
#             low_cpu_mem_usage=True,
#         )
#         logger.info("Model loaded successfully.")

#         # Log model's label2id and id2label if available
#         if hasattr(model.config, 'id2label'):
#             logger.info(f"Model id2label: {model.config.id2label}")
#         if hasattr(model.config, 'label2id'):
#             logger.info(f"Model label2id: {model.config.label2id}")

#         # Force garbage collection to free up memory
#         gc.collect()
#         if torch.cuda.is_available():
#             torch.cuda.empty_cache()
#     except Exception as e:
#         logger.error(f"Error loading model or tokenizer: {e}")
#         logger.error(f"Traceback: {traceback.format_exc()}")
#         raise

# @app.on_event("startup")
# async def startup_event():
#     """Load the model when the application starts."""
#     try:
#         load_model()
#     except Exception as e:
#         logger.error(f"Failed to load model: {e}")
#         raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")

# # Function to make predictions
# def predict(text):
#     inputs = tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=128)
#     with torch.no_grad():
#         outputs = model(**inputs)
#     return outputs.logits

# # Combine relevant columns into a single text input
# def combine_text(row):
#     text_parts = [
#         str(row.get('Description', '')),
#         f"Amount: {row.get('Amount', '')}",
#         str(row.get('Extended Details', '')),
#         str(row.get('Appears On Your Statement As', '')),
#         str(row.get('Address', '')),
#         str(row.get('City/State', '')),
#         str(row.get('Zip Code', '')),
#         str(row.get('Country', '')),
#         str(row.get('CC Name', ''))
#     ]
#     text_parts = [part for part in text_parts if str(part).lower() != 'nan']
#     return ' '.join(text_parts)

# # Function to get predictions and explanations
# def get_predictions_and_explanations(text):
#     result = predict(text)
#     logits = result[0]

#     # Get top 2 predictions
#     top2 = torch.topk(logits, 2)
#     top_indices = top2.indices.tolist()
#     top_scores = top2.values.tolist()

#     top_prediction_idx = top_indices[0]
#     top_score = top_scores[0]

#     logger.debug(f"Predicted index: {top_prediction_idx}, Score: {top_score}")

#     # Check if the model has id2label mapping
#     if hasattr(model.config, 'id2label'):
#         predicted_label = model.config.id2label.get(top_prediction_idx, str(top_prediction_idx))
#         logger.debug(f"Predicted label from id2label: {predicted_label}")
#         try:
#             predicted_gl = int(predicted_label)
#         except ValueError:
#             predicted_gl = top_prediction_idx
#             logger.debug(f"Could not convert predicted label to int, using index: {predicted_gl}")
#     else:
#         predicted_gl = top_prediction_idx
#         logger.debug(f"No id2label mapping, using index: {predicted_gl}")

#     predicted_category = gl_categories.get(predicted_gl, "Unknown")
#     logger.debug(f"Predicted GL: {predicted_gl}, Category: {predicted_category}")

#     alternative_prediction_idx = top_indices[1] if len(top_indices) > 1 else None
#     alternative_score = top_scores[1] if len(top_scores) > 1 else None

#     if alternative_prediction_idx is not None:
#         if hasattr(model.config, 'id2label'):
#             alternative_label = model.config.id2label.get(alternative_prediction_idx, str(alternative_prediction_idx))
#             try:
#                 alternative_gl = int(alternative_label)
#             except ValueError:
#                 alternative_gl = alternative_prediction_idx
#         else:
#             alternative_gl = alternative_prediction_idx
#         alternative_category = gl_categories.get(alternative_gl, "Unknown")
#     else:
#         alternative_gl = None
#         alternative_category = None

#     explanation = f"The model classified this as '{predicted_category}' based on the provided description and details."

#     return predicted_gl, predicted_category, top_score, alternative_gl, alternative_category, alternative_score, explanation

# @app.get("/", response_class=HTMLResponse)
# async def read_root(request: Request):
#     return templates.TemplateResponse("index.html", {"request": request})

# @app.post("/upload", response_class=HTMLResponse)
# async def upload_file(request: Request, file: UploadFile = File(...)):
#     # Save the uploaded file temporarily
#     temp_file_path = os.path.join(tempfile.gettempdir(), file.filename)
#     with open(temp_file_path, "wb") as buffer:
#         buffer.write(await file.read())

#     return templates.TemplateResponse("index.html", {"request": request, "file_uploaded": True, "file_path": temp_file_path})

# @app.post("/predict", response_class=HTMLResponse)
# async def predict_file(request: Request, file_path: str = Form(...)):
#     try:
#         # Load the Excel file
#         data = pd.read_excel(file_path)

#         # Apply the combine_text function
#         data['Combined_Text'] = data.apply(combine_text, axis=1)

#         # Apply the prediction function to the first row for debugging
#         first_row_text = data['Combined_Text'].iloc[0]
#         logger.debug(f"First row text: {first_row_text}")
#         first_prediction = get_predictions_and_explanations(first_row_text)
#         logger.debug(f"First prediction: {first_prediction}")

#         # Apply the prediction function to all rows
#         predictions = data['Combined_Text'].apply(get_predictions_and_explanations)

#         # Convert the list of tuples to a DataFrame
#         predictions_df = pd.DataFrame(predictions.tolist(), columns=[
#             'Predicted_GL_Account',
#             'Predicted_Category',
#             'Score',
#             'Alternative_GL_Account',
#             'Alternative_Category',
#             'Alternative_Score',
#             'Explanation'
#         ])

#         # Concatenate the predictions DataFrame with the original DataFrame
#         data = pd.concat([data, predictions_df], axis=1)

#         # Save the updated DataFrame to a new Excel file
#         output_file = os.path.join(tempfile.gettempdir(), f"expenses_with_predictions_{uuid.uuid4()}.xlsx")
#         data.to_excel(output_file, index=False)

#         return templates.TemplateResponse("download.html", {"request": request, "output_file": output_file})
#     except Exception as e:
#         logger.error(f"Error during prediction: {e}")
#         logger.error(f"Traceback: {traceback.format_exc()}")
#         raise HTTPException(status_code=500, detail=f"Error during prediction: {e}")

# @app.get("/download/{file_path:path}", response_class=FileResponse)
# async def download_file(file_path: str):
#     return FileResponse(file_path, filename=os.path.basename(file_path))

# @app.post("/back", response_class=HTMLResponse)
# async def back(request: Request):
#     return templates.TemplateResponse("index.html", {"request": request})
















# from fastapi import FastAPI, UploadFile, File, Request, Form, HTTPException
# from fastapi.responses import HTMLResponse, FileResponse
# from fastapi.staticfiles import StaticFiles
# from fastapi.templating import Jinja2Templates
# from transformers import AutoModelForSequenceClassification, AutoTokenizer
# import pandas as pd
# import os
# import tempfile
# import uuid
# import logging
# import traceback
# import torch
# import gc

# # Setup logging
# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

# app = FastAPI()

# # Mount static files
# app.mount("/static", StaticFiles(directory="app/static"), name="static")

# # Setup templates
# templates = Jinja2Templates(directory="app/templates")

# # GL account mapping
# gl_categories = {
#     54820: "Personal Expenses on Bus. CC",
#     61100: "Marketing",
#     61110: "Hotel Charges",
#     61120: "Airfares",
#     61130: "Taxi Fares",
#     61131: "Car Rental Charges & Parking",
#     61133: "Train fares",
#     61200: "Entertainment and PR",
#     61215: "Meals",
#     63100: "Gasoline and Motor Oil",
#     64100: "Software",
#     64101: "Hardware",
#     64200: "Consultant Services",
#     64210: "Consultant Svcs not deducted",
#     65505: "Accounting & Legal Services",
#     65600: "Office Supplies",
#     65700: "Phone and Fax",
#     67500: "Other Costs of Operations",
#     80100: "Credit Card Interest and Fees"
# }

# # Global variables for model and tokenizer
# model = None
# tokenizer = None

# def load_model():
#     """Load model and tokenizer from the local directory."""
#     global model, tokenizer
#     try:
#         logger.info("Loading tokenizer...")
#         tokenizer = AutoTokenizer.from_pretrained("./fine_tuned_model_roberta")
#         logger.info("Tokenizer loaded successfully.")

#         logger.info("Loading model...")
#         model = AutoModelForSequenceClassification.from_pretrained(
#             "./fine_tuned_model_roberta",
#             torch_dtype=torch.float16,  # Use float16 to reduce memory usage
#             low_cpu_mem_usage=True,     # Reduce memory usage during loading
#         )
#         logger.info("Model loaded successfully.")

#         # Force garbage collection to free up memory
#         gc.collect()
#         if torch.cuda.is_available():
#             torch.cuda.empty_cache()
#     except Exception as e:
#         logger.error(f"Error loading model or tokenizer: {e}")
#         logger.error(f"Traceback: {traceback.format_exc()}")
#         raise

# @app.on_event("startup")
# async def startup_event():
#     """Load the model when the application starts."""
#     try:
#         load_model()
#     except Exception as e:
#         logger.error(f"Failed to load model: {e}")
#         raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")

# # Function to make predictions
# def predict(text):
#     inputs = tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=128)
#     with torch.no_grad():
#         outputs = model(**inputs)
#     return outputs.logits

# # Combine relevant columns into a single text input
# def combine_text(row):
#     text_parts = [
#         str(row.get('Description', '')),
#         f"Amount: {row.get('Amount', '')}",
#         str(row.get('Extended Details', '')),
#         str(row.get('Appears On Your Statement As', '')),
#         str(row.get('Address', '')),
#         str(row.get('City/State', '')),
#         str(row.get('Zip Code', '')),
#         str(row.get('Country', '')),
#         str(row.get('CC Name', ''))
#     ]
#     text_parts = [part for part in text_parts if str(part).lower() != 'nan']
#     return ' '.join(text_parts)

# # Function to get predictions and explanations
# def get_predictions_and_explanations(text):
#     result = predict(text)
#     logits = result[0]

#     # Get top 2 predictions
#     top2 = torch.topk(logits, 2)
#     top_indices = top2.indices.tolist()
#     top_scores = top2.values.tolist()

#     top_prediction_idx = top_indices[0]
#     top_score = top_scores[0]
#     predicted_category = gl_categories.get(top_prediction_idx, "Unknown")

#     alternative_prediction_idx = top_indices[1] if len(top_indices) > 1 else None
#     alternative_score = top_scores[1] if len(top_scores) > 1 else None
#     alternative_category = gl_categories.get(alternative_prediction_idx, "Unknown") if alternative_prediction_idx else None

#     explanation = f"The model classified this as '{predicted_category}' based on the provided description and details."

#     return top_prediction_idx, predicted_category, top_score, alternative_prediction_idx, alternative_category, alternative_score, explanation

# @app.get("/", response_class=HTMLResponse)
# async def read_root(request: Request):
#     return templates.TemplateResponse("index.html", {"request": request})

# @app.post("/upload", response_class=HTMLResponse)
# async def upload_file(request: Request, file: UploadFile = File(...)):
#     # Save the uploaded file temporarily
#     temp_file_path = os.path.join(tempfile.gettempdir(), file.filename)
#     with open(temp_file_path, "wb") as buffer:
#         buffer.write(await file.read())

#     return templates.TemplateResponse("index.html", {"request": request, "file_uploaded": True, "file_path": temp_file_path})

# @app.post("/predict", response_class=HTMLResponse)
# async def predict_file(request: Request, file_path: str = Form(...)):
#     try:
#         # Load the Excel file
#         data = pd.read_excel(file_path)

#         # Apply the combine_text function
#         data['Combined_Text'] = data.apply(combine_text, axis=1)

#         # Apply the prediction function
#         predictions = data['Combined_Text'].apply(get_predictions_and_explanations)

#         # Convert the list of tuples to a DataFrame
#         predictions_df = pd.DataFrame(predictions.tolist(), columns=[
#             'Predicted_GL_Account',
#             'Predicted_Category',
#             'Score',
#             'Alternative_GL_Account',
#             'Alternative_Category',
#             'Alternative_Score',
#             'Explanation'
#         ])

#         # Concatenate the predictions DataFrame with the original DataFrame
#         data = pd.concat([data, predictions_df], axis=1)

#         # Save the updated DataFrame to a new Excel file
#         output_file = os.path.join(tempfile.gettempdir(), f"expenses_with_predictions_{uuid.uuid4()}.xlsx")
#         data.to_excel(output_file, index=False)

#         return templates.TemplateResponse("download.html", {"request": request, "output_file": output_file})
#     except Exception as e:
#         logger.error(f"Error during prediction: {e}")
#         logger.error(f"Traceback: {traceback.format_exc()}")
#         raise HTTPException(status_code=500, detail=f"Error during prediction: {e}")

# @app.get("/download/{file_path:path}", response_class=FileResponse)
# async def download_file(file_path: str):
#     return FileResponse(file_path, filename=os.path.basename(file_path))

# @app.post("/back", response_class=HTMLResponse)
# async def back(request: Request):
#     return templates.TemplateResponse("index.html", {"request": request})
















# from fastapi import FastAPI, UploadFile, File, Request, Form
# from fastapi.responses import HTMLResponse, FileResponse
# from fastapi.staticfiles import StaticFiles
# from fastapi.templating import Jinja2Templates
# from azure.storage.blob import BlobServiceClient
# from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
# import pandas as pd
# import os
# import tempfile
# import uuid
# from dotenv import load_dotenv
# import torch

# # Load environment variables
# load_dotenv()

# app = FastAPI()

# # Mount static files
# app.mount("/static", StaticFiles(directory="app/static"), name="static")

# # Setup templates
# templates = Jinja2Templates(directory="app/templates")

# # GL account mapping
# gl_categories = {
#     54820: "Personal Expenses on Bus. CC",
#     61100: "Marketing",
#     61110: "Hotel Charges",
#     61120: "Airfares",
#     61130: "Taxi Fares",
#     61131: "Car Rental Charges & Parking",
#     61133: "Train fares",
#     61200: "Entertainment and PR",
#     61215: "Meals",
#     63100: "Gasoline and Motor Oil",
#     64100: "Software",
#     64101: "Hardware",
#     64200: "Consultant Services",
#     64210: "Consultant Svcs not deducted",
#     65505: "Accounting & Legal Services",
#     65600: "Office Supplies",
#     65700: "Phone and Fax",
#     67500: "Other Costs of Operations",
#     80100: "Credit Card Interest and Fees"
# }

# # Global variables for model and tokenizer
# model = None
# tokenizer = None
# classifier = None

# def download_model_from_blob():
#     """Download model files from Azure Blob Storage to a temporary directory."""
#     global model, tokenizer, classifier

#     storage_account_name = os.getenv("STORAGE_ACCOUNT_NAME")
#     storage_account_key = os.getenv("STORAGE_ACCOUNT_KEY")
#     container_name = os.getenv("CONTAINER_NAME")
#     blob_prefix = os.getenv("MODEL_BLOB_PREFIX")

#     # Create a temporary directory to store the model
#     temp_dir = tempfile.mkdtemp()
#     model_dir = os.path.join(temp_dir, blob_prefix)

#     # Create a BlobServiceClient
#     connection_string = f"DefaultEndpointsProtocol=https;AccountName={storage_account_name};AccountKey={storage_account_key};EndpointSuffix=core.windows.net"
#     blob_service_client = BlobServiceClient.from_connection_string(connection_string)

#     # Get a reference to the container
#     container_client = blob_service_client.get_container_client(container_name)

#     # Download each blob in the container to the temporary directory
#     for blob in container_client.list_blobs(name_starts_with=blob_prefix):
#         blob_client = container_client.get_blob_client(blob)
#         download_file_path = os.path.join(temp_dir, blob.name)
#         os.makedirs(os.path.dirname(download_file_path), exist_ok=True)
#         with open(download_file_path, "wb") as download_file:
#             download_file.write(blob_client.download_blob().readall())

#     # Load the model and tokenizer
#     model = AutoModelForSequenceClassification.from_pretrained(os.path.join(temp_dir, blob_prefix))
#     tokenizer = AutoTokenizer.from_pretrained(os.path.join(temp_dir, blob_prefix))
#     classifier = pipeline(
#         "text-classification",
#         model=model,
#         tokenizer=tokenizer,
#         top_k=2
#     )

# @app.on_event("startup")
# async def startup_event():
#     """Load the model when the application starts."""
#     download_model_from_blob()

# # Combine relevant columns into a single text input
# def combine_text(row):
#     text_parts = [
#         str(row.get('Description', '')),
#         f"Amount: {row.get('Amount', '')}",
#         str(row.get('Extended Details', '')),
#         str(row.get('Appears On Your Statement As', '')),
#         str(row.get('Address', '')),
#         str(row.get('City/State', '')),
#         str(row.get('Zip Code', '')),
#         str(row.get('Country', '')),
#         str(row.get('CC Name', ''))
#     ]
#     text_parts = [part for part in text_parts if str(part).lower() != 'nan']
#     return ' '.join(text_parts)

# # Function to get predictions and explanations
# def get_predictions_and_explanations(text):
#     result = classifier(text)
#     predictions = result[0]

#     top_prediction = predictions[0]
#     second_prediction = predictions[1] if len(predictions) > 1 else None

#     predicted_gl = int(top_prediction['label'])
#     predicted_category = gl_categories.get(predicted_gl, "Unknown")

#     alternative_gl = int(second_prediction['label']) if second_prediction else None
#     alternative_category = gl_categories.get(alternative_gl, "Unknown") if alternative_gl else None

#     explanation = f"The model classified this as '{predicted_category}' based on the provided description and details."

#     return predicted_gl, predicted_category, top_prediction['score'], alternative_gl, alternative_category, second_prediction['score'] if second_prediction else None, explanation

# @app.get("/", response_class=HTMLResponse)
# async def read_root(request: Request):
#     return templates.TemplateResponse("index.html", {"request": request})

# @app.post("/upload", response_class=HTMLResponse)
# async def upload_file(request: Request, file: UploadFile = File(...)):
#     # Save the uploaded file temporarily
#     temp_file_path = os.path.join(tempfile.gettempdir(), file.filename)
#     with open(temp_file_path, "wb") as buffer:
#         buffer.write(await file.read())

#     return templates.TemplateResponse("index.html", {"request": request, "file_uploaded": True, "file_path": temp_file_path})

# @app.post("/predict", response_class=HTMLResponse)
# async def predict(request: Request, file_path: str = Form(...)):
#     # Load the Excel file
#     data = pd.read_excel(file_path)

#     # Apply the combine_text function
#     data['Combined_Text'] = data.apply(combine_text, axis=1)

#     # Apply the prediction function
#     predictions = data['Combined_Text'].apply(get_predictions_and_explanations)

#     # Convert the list of tuples to a DataFrame
#     predictions_df = pd.DataFrame(predictions.tolist(), columns=[
#         'Predicted_GL_Account',
#         'Predicted_Category',
#         'Score',
#         'Alternative_GL_Account',
#         'Alternative_Category',
#         'Alternative_Score',
#         'Explanation'
#     ])

#     # Concatenate the predictions DataFrame with the original DataFrame
#     data = pd.concat([data, predictions_df], axis=1)

#     # Save the updated DataFrame to a new Excel file
#     output_file = os.path.join(tempfile.gettempdir(), f"expenses_with_predictions_{uuid.uuid4()}.xlsx")
#     data.to_excel(output_file, index=False)

#     return templates.TemplateResponse("download.html", {"request": request, "output_file": output_file})

# @app.get("/download/{file_path:path}", response_class=FileResponse)
# async def download_file(file_path: str):
#     return FileResponse(file_path, filename=os.path.basename(file_path))

# @app.post("/back", response_class=HTMLResponse)
# async def back(request: Request):
#     return templates.TemplateResponse("index.html", {"request": request})