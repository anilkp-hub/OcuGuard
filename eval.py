import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from src.data_loader import get_dataloaders
from src.model import build_model
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate():
    _, _, test_loader, classes = get_dataloaders()
    
    # Load Model
    model = build_model(num_classes=len(classes))
    model.load_state_dict(torch.load("models/best_model.pth", map_location=device))
    model.to(device)
    model.eval()
    
    y_true = []
    y_pred = []
    
    print("🔍 Evaluating on Test Set...")
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            
    # Classification Report
    print("\n📑 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=classes))
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    print("✅ Confusion matrix saved as confusion_matrix.png")

if __name__ == "__main__":
    evaluate()