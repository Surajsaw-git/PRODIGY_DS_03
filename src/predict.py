import os
import logging
import pickle
import pandas as pd
import numpy as np

# Setup logging
log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'logs')
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, 'model_inference.log')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def predict_single_customer(customer_dict, models_dir):
    """
    Loads pickles and predicts subscription for a single customer dictionary.
    
    Parameters:
    -----------
    customer_dict : dict
        Demographic and behavioral customer attributes.
    models_dir : str
        Path to models directory containing the pickles.
        
    Returns:
    --------
    dict
        Prediction results (class and probability).
    """
    pipeline_path = os.path.join(models_dir, 'preprocessing_pipeline.pkl')
    model_path = os.path.join(models_dir, 'decision_tree_model.pkl')
    
    if not os.path.exists(pipeline_path) or not os.path.exists(model_path):
        raise FileNotFoundError("Preprocessing pipeline or model pickle file not found in models directory.")
        
    # Load pickles
    logger.info("Loading preprocessing pipeline and trained decision tree model...")
    with open(pipeline_path, 'rb') as f:
        preprocessor = pickle.load(f)
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
        
    # Convert input to DataFrame
    df_input = pd.DataFrame([customer_dict])
    logger.info(f"Input passenger data:\n{df_input.to_string(index=False)}")
    
    # Preprocess inputs
    logger.info("Transforming inputs using preprocessor...")
    transformed_input = preprocessor.transform(df_input)
    
    # Predict
    prediction_class = model.predict(transformed_input)[0]
    prediction_prob = model.predict_proba(transformed_input)[0, 1]
    
    result = {
        'subscription_prediction': 'Yes (Will Subscribe)' if prediction_class == 1 else 'No (Will Not Subscribe)',
        'probability_score': round(float(prediction_prob), 4)
    }
    
    logger.info(f"Prediction Result: {result['subscription_prediction']} (Probability: {result['probability_score']:.4f})")
    return result

def main():
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(base_dir, '..', 'models')
        
        # Demo Case 1: Engaged client with previous success (Expected: YES)
        customer_demo_yes = {
            'age': 35,
            'job': 'technician',
            'marital': 'married',
            'education': 'tertiary',
            'default': 'no',
            'balance': 1500,
            'housing': 'no',
            'loan': 'no',
            'contact': 'cellular',
            'day': 12,
            'month': 'aug',
            'duration': 850,       # Long call duration (high engagement)
            'campaign': 1,
            'pdays': 90,
            'previous': 2,
            'poutcome': 'success'  # Previous success (highly positive signal)
        }
        
        # Demo Case 2: Unengaged client, cold contact (Expected: NO)
        customer_demo_no = {
            'age': 45,
            'job': 'blue-collar',
            'marital': 'married',
            'education': 'secondary',
            'default': 'no',
            'balance': 50,
            'housing': 'yes',
            'loan': 'yes',
            'contact': 'telephone',
            'day': 5,
            'month': 'may',
            'duration': 45,        # Very short call (low engagement)
            'campaign': 4,
            'pdays': -1,
            'previous': 0,
            'poutcome': 'unknown'
        }
        
        print("\n=== RUNNING SUBSCRIPTION DEMO 1: HIGH ENGAGEMENT CUSTOMER ===")
        res_yes = predict_single_customer(customer_demo_yes, models_dir)
        print(f"Prediction: {res_yes['subscription_prediction']}")
        print(f"Probability: {res_yes['probability_score']}")
        
        print("\n=== RUNNING SUBSCRIPTION DEMO 2: LOW ENGAGEMENT CUSTOMER ===")
        res_no = predict_single_customer(customer_demo_no, models_dir)
        print(f"Prediction: {res_no['subscription_prediction']}")
        print(f"Probability: {res_no['probability_score']}")
        print()
        
    except Exception as e:
        logger.error(f"Inference demo failed: {e}", exc_info=True)
        exit(1)

if __name__ == "__main__":
    main()
