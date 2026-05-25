from src.models.predict import predict_sales

result = predict_sales(
    150,
    25,
    30
)

print("Predicted Sales:", result)