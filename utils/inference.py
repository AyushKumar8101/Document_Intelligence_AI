from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification
import torch


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():

    processor = LayoutLMv3Processor.from_pretrained(
        "models/best_layoutlmv3_model"
    )

    model = LayoutLMv3ForTokenClassification.from_pretrained(
        "models/best_layoutlmv3_model"
    )

    model.to(device)
    model.eval()

    return processor, model


def predict_document(image, words, boxes, processor, model):

    encoding = processor(
        image,
        words,
        boxes=boxes,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )

    word_ids = encoding.word_ids(batch_index=0)

    encoding = {
        k: v.to(device)
        for k, v in encoding.items()
    }

    with torch.no_grad():
        outputs = model(**encoding)

    predictions = outputs.logits.argmax(dim=-1)[0].cpu().tolist()

    predicted_labels = []

    seen_words = set()

    for token_prediction, word_id in zip(predictions, word_ids):

        if word_id is None:
            continue

        if word_id in seen_words:
            continue

        seen_words.add(word_id)

        label = model.config.id2label[token_prediction]

        predicted_labels.append(label)

    return predicted_labels