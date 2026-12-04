from vrpolice.classifier import ToxicityModel
import argparse
import json
import os
def binary_metrics(labels,flags):
    f_n, f_p,t_p = 0,0,0
    for i,j in zip(labels,flags):
        if i== 1 and j== 0:
            f_n+= 1
        elif i== 0 and j== 1:
            f_p+= 1
        elif i== 1 and j== 1:
            t_p+= 1
    toxic_counts = sum(i for i in labels)
    flagged_counts = sum(i for i in flags)
    precision = t_p / (t_p + f_p) if t_p + f_p > 0 else 0.0
    recall= t_p / (t_p + f_n) if t_p + f_n > 0 else 0.0
    if precision == 0 and recall == 0:
        f_1 = 0
    else:
        f_1= round(2*precision*recall/(precision+recall),4)
    flag_ratio= round(flagged_counts/ len(labels),4)
    toxic_ratio= round(toxic_counts/ len(labels),4)
    if toxic_ratio == 0:
        times_greater = None
    else:
        times_greater = round(flagged_counts/toxic_counts,2)
    return{
        "precision":precision,
        "recall": recall,
        "f1_score":f_1,
        "flag_ratio":flag_ratio,
        "toxic_ratio":toxic_ratio,
        "times_greater":times_greater,
        "truepositives":t_p,
        "falsepositives":f_p,
        'falsenegatives':f_n
    }

def compare(texts, labels,models,threshold = 0.5):
    results = {}
    for model_name,model in models.items():
        score_table = model.score(texts)
        flags = [1 if score >= threshold else 0 for score in score_table]
        metric_result_per_model = binary_metrics(labels,flags)
        results[model_name] = metric_result_per_model
    return results

DEFAULT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
class SentimentModel:
    def __init__(self, model_name = DEFAULT_MODEL,batch_size = 32):
        from transformers import pipeline
        self.batch_size = batch_size
        self.pipe = pipeline("text-classification", model= model_name, top_k=None)
    def score(self,texts):
        output = self.pipe(texts, batch_size = self.batch_size,truncation=True)
        return [d["score"] for out in output for d in out if d["label"] == "NEGATIVE"]
    
def load_civil_comments(n,seed= 0,label_threshold = 0.5):   
    from datasets import load_dataset
    data = load_dataset("google/civil_comments", split="test")
    data = data.shuffle(seed = seed)
    data_segment = data.select(range(n))
    toxicity,txt = list(data_segment["toxicity"]),list(data_segment["text"])
    labels = [1 if score >= label_threshold else 0 for score in toxicity]
    return (txt,labels)



def print_table(results, n):
    print(f"\n{n} human-labeled comments from Civil Comments (toxic = rater score >= 0.5)\n")
    print(f"{'Model':<12} {'Flagged':>8} {'True':>7} {'Over':>7} {'Precision':>10} {'Recall':>7} {'F1':>6}")
    for name, m in results.items():
        over = f"{m['times_greater']:.2f}x" if m["times_greater"] is not None else "n/a"
        print(f"{name:<12} {m['flag_ratio']:>8.1%} {m['toxic_ratio']:>7.1%} {over:>7} "
              f"{m['precision']:>10.1%} {m['recall']:>7.1%} {m['f1_score']:>6.3f}")


def main():
    parser = argparse.ArgumentParser(description="Compare the sentiment proxy with the toxicity model.")
    parser.add_argument("--n", type=int, default=3000, help="number of comments to sample")
    parser.add_argument("--seed", type=int, default=0, help="random seed for sampling")
    parser.add_argument("--threshold", type=float, default=0.5, help="model score at which a comment is flagged")
    parser.add_argument("--output", default="outputs", help="folder for model_comparison.json")
    args = parser.parse_args()

    print(f"Loading {args.n} comments...")
    texts, labels = load_civil_comments(args.n, args.seed)

    print("Loading models...")
    models = {"sentiment": SentimentModel(), "toxicity": ToxicityModel()}

    print("Scoring...")
    results = compare(texts, labels, models, args.threshold)
    print_table(results, args.n)

    os.makedirs(args.output, exist_ok=True)
    path = os.path.join(args.output, "model_comparison.json")
    with open(path, "w") as f:
        json.dump({"dataset": "google/civil_comments (test split)",
                   "label_rule": "toxicity >= 0.5",
                   "n": args.n, "seed": args.seed, "model_threshold": args.threshold,
                   "results": results}, f, indent=2)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()