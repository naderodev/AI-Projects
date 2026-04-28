from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# dataset (exemple IMDb)
#dataset = load_dataset("imdb")

#tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    
    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall
    }

#def tokenize(example):
    #return tokenizer(example["text"], truncation=True, padding="max_length")

#dataset = dataset.map(tokenize, batched=True)

#model = AutoModelForSequenceClassification.from_pretrained(
    #"distilbert-base-uncased", num_labels=2
#)

training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=1,
    evaluation_strategy="epoch"
)

#trainer = Trainer(
    #model=model,
    #args=training_args,
    #train_dataset=dataset["train"].shuffle(seed=42).select(range(2000)),
    #eval_dataset=dataset["test"].shuffle(seed=42).select(range(1000))
#)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=...,
    eval_dataset=...,
    compute_metrics=compute_metrics
)

trainer.train()