import json
import os
import argparse
import re

def extract_pred(video_llm_output):
    video_llm_output = video_llm_output.lower()
    if video_llm_output.startswith("yes"):
        return "Yes."
    elif video_llm_output.startswith("no"):
        return "No."
    else:
        return None
    
def extract_choices(question):
    choices = dict(re.findall(r'([A-D])\.\s*(\d+)', question))
    choices = {k: int(v) for k, v in choices.items()}
    return choices


def main(predictions, **kwargs):

    total_questions = 0
    total_correct = 0
    total_dist = 0
    for split, pred_dict in predictions.items():
        correct = 0

        gt_answer = pred_dict['qa'][0]['answer']
        pred = pred_dict['qa'][0]['prediction']
        
        if gt_answer == pred:
            correct += 1

        total_questions += 1
        total_correct += correct

        # if is_measure_dist:
        #     choices = extract_choices(pred_dict['qa'][0]['question'])
        #     try:
        #         total_dist += abs(choices[gt_answer] - choices[pred])
        #     except:
        #         print (f"error: {pred_dict['qa'][0]['question']}")
        #         continue
    
    print (f"overall: ques: {total_questions}, correct: {total_correct}, acc: {total_correct / total_questions}")
    
    from datetime import datetime 
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(os.path.dirname(args.input_file), f"eval.txt")

    with open(output_dir, 'a') as f:
        f.write(f"[{timestamp}] Result for {args.input_file}:\n")
        f.write(f"[{timestamp}] ques: {total_questions}, correct: {total_correct}, acc: {total_correct / total_questions:.4f}\n\n")

    # if is_measure_dist:
    #     print (f"average dist: {total_dist / total_questions}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_file', required=True)
    args = parser.parse_args()

    input_file = args.input_file
    with open(input_file, 'r') as f:
        predictions = json.load(f)
   
    predictions = dict(sorted(predictions.items(), key=lambda x: x[0]))
    
    main(predictions, **vars(args))