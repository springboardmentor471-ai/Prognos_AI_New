from flask import Flask, render_template, request
import pandas as pd

app = Flask(__name__)

@app.route("/")
def home():
    df = pd.read_csv("final_predictions_with_alerts.csv")

    # 🔘 FILTER
    filter_type = request.args.get("filter", "All")

    if filter_type != "All":
        df_filtered = df[df["Alert"] == filter_type]
    else:
        df_filtered = df

    # 📊 ALERT COUNTS
    counts = df["Alert"].value_counts().to_dict()

    labels = list(counts.keys())
    values = list(counts.values())

    # 📈 RUL TREND
    df_sorted = df_filtered.sort_values(by="Engine_ID")

    rul_x = df_sorted["Engine_ID"].tolist()
    rul_y = df_sorted["Predicted_RUL"].tolist()

    return render_template(
        "index.html",
        data=df_filtered.to_dict(orient="records"),
        counts=counts,
        labels=labels,
        values=values,
        filter_type=filter_type,
        rul_x=rul_x,
        rul_y=rul_y
    )

if __name__ == "__main__":
    app.run(debug=True)