
import pandas as pd
from tqdm import tqdm
from chat import get_answer, llm

def is_correct(generated_answer: str, ground_truth_answer: str) -> bool:
    """Use an LLM to check if the generated answer is correct."""
    if not generated_answer:
        return False

    prompt = f"""
    You are an evaluator. Your task is to determine if the "Generated Answer" is a correct and faithful representation of the "Ground Truth Answer".
    The "Generated Answer" may be a more conversational or summarized version of the "Ground Truth Answer".
    Your response should be a single word: "yes" or "no".

    Ground Truth Answer:
    {ground_truth_answer}

    Generated Answer:
    {generated_answer}

    Is the "Generated Answer" correct? (yes/no):
    """
    
    response = llm.complete(prompt)
    return response.text.strip().lower() == "yes"

def run_evaluation(validation_df: pd.DataFrame):
    """Run evaluation on the validation dataset."""
    if not 'questions' in validation_df.columns or not 'answers' in validation_df.columns:
        raise ValueError("Validation CSV must have 'questions' and 'answers' columns.")

    correct_predictions = 0
    total_predictions = len(validation_df)
    wrong_answers = []

    for _, row in tqdm(validation_df.iterrows(), total=total_predictions, desc="Running Evaluation"):
        question = row['questions']
        ground_truth_answer = row['answers']
        
        result = get_answer(question)
        
        if result is None:
            generated_answer = None
        else:
            generated_answer, _ = result

        if is_correct(generated_answer, ground_truth_answer):
            correct_predictions += 1
        else:
            wrong_answers.append({
                "question": question,
                "ground_truth_answer": ground_truth_answer,
                "generated_answer": generated_answer
            })

    accuracy = correct_predictions / total_predictions

    return {
        "accuracy": accuracy,
        "correct_predictions": correct_predictions,
        "total_predictions": total_predictions,
        "wrong_answers": wrong_answers
    }
