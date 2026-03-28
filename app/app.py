from flask import Flask, render_template_string, request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import base64
from io import BytesIO
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Load dataset
df = pd.read_csv("data/featured_data.csv")

# Encode target
le = LabelEncoder()
df["delay_reason"] = le.fit_transform(df["delay_reason"])

X = df.drop(columns=["delay_reason"])
y = df["delay_reason"]

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)


def plot_to_img(fig):
    img = BytesIO()
    fig.savefig(img, format='png')
    img.seek(0)
    return base64.b64encode(img.getvalue()).decode()


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        try:
            pickup_lat = float(request.form["pickup_lat"])
            pickup_lon = float(request.form["pickup_lon"])
            drop_lat = float(request.form["drop_lat"])
            drop_lon = float(request.form["drop_lon"])
            predicted_time = float(request.form["predicted_time"])
            actual_time = float(request.form["actual_time"])
            traffic_rate = float(request.form["traffic_rate"])
            driver_rating = float(request.form["driver_rating"])
            review_score = float(request.form["review_score"])

            # Auto calculations
            delay = actual_time - predicted_time
            distance = ((pickup_lat - drop_lat)**2 + (pickup_lon - drop_lon)**2)**0.5
            honesty = max(1, 10 - delay)

            input_data = [[
                pickup_lat, pickup_lon,
                drop_lat, drop_lon,
                predicted_time, actual_time,
                traffic_rate, driver_rating,
                review_score,
                delay, honesty, distance
            ]]

            pred = model.predict(input_data)[0]
            prediction = le.inverse_transform([pred])[0]

        except Exception as e:
            prediction = f"Error: {str(e)}"

    # Graph 1
    fig1, ax1 = plt.subplots()
    ax1.scatter(df["traffic_rate"], df["delay"], alpha=0.5)
    ax1.set_title("Traffic vs Delay")
    img1 = plot_to_img(fig1)

    # Graph 2
    fig2, ax2 = plt.subplots()
    df["delay_reason"].value_counts().plot(kind='bar', ax=ax2)
    ax2.set_title("Delay Reason Distribution")
    img2 = plot_to_img(fig2)

    # Graph 3 (NEW: honesty)
    fig3, ax3 = plt.subplots()
    ax3.hist(df["honesty"], bins=20)
    ax3.set_title("Driver Honesty Distribution")
    img3 = plot_to_img(fig3)

    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Uber Delay Prediction</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">

        <style>
            body {
                background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
                color: white;
            }
            .card {
                background: rgba(255,255,255,0.08);
                backdrop-filter: blur(10px);
                border-radius: 15px;
                padding: 20px;
                box-shadow: 0 0 20px rgba(0,0,0,0.5);
            }
            h1 {
                text-align: center;
                margin-bottom: 30px;
            }
            input {
                margin-bottom: 10px;
            }
        </style>
    </head>

    <body>
    <div class="container mt-5">

        <h1>🚗 Uber Delay Prediction System</h1>

        <div class="row">
            <div class="col-md-5">
                <div class="card">
                    <h4>🔮 Predict Delay Reason</h4>

                    <form method="POST">
                        <input class="form-control" name="pickup_lat" placeholder="Pickup Latitude" required>
                        <input class="form-control" name="pickup_lon" placeholder="Pickup Longitude" required>
                        <input class="form-control" name="drop_lat" placeholder="Drop Latitude" required>
                        <input class="form-control" name="drop_lon" placeholder="Drop Longitude" required>
                        <input class="form-control" name="predicted_time" placeholder="Predicted Time" required>
                        <input class="form-control" name="actual_time" placeholder="Actual Time" required>
                        <input class="form-control" name="traffic_rate" placeholder="Traffic Rate %" required>
                        <input class="form-control" name="driver_rating" placeholder="Driver Rating" required>
                        <input class="form-control" name="review_score" placeholder="Review Score" required>

                        <button class="btn btn-success w-100 mt-2">Predict</button>
                    </form>

                    {% if prediction %}
                    <div class="alert alert-info mt-3 text-dark">
                        <strong>Prediction:</strong> {{ prediction }}
                    </div>
                    {% endif %}
                </div>
            </div>

            <div class="col-md-7">
                <div class="card">
                    <h4>📊 Analytics Dashboard</h4>

                    <img src="data:image/png;base64,{{img1}}" class="img-fluid mb-3"/>
                    <img src="data:image/png;base64,{{img2}}" class="img-fluid mb-3"/>
                    <img src="data:image/png;base64,{{img3}}" class="img-fluid"/>
                </div>
            </div>
        </div>

        <div class="row mt-4">
            <div class="card">
                <h4>📋 Dataset Preview</h4>
                {{ table | safe }}
            </div>
        </div>

    </div>
    </body>
    </html>
    """

    return render_template_string(
        html,
        prediction=prediction,
        img1=img1,
        img2=img2,
        img3=img3,
        table=df.head().to_html(classes="table table-dark table-striped")
    )


if __name__ == "__main__":
    app.run(debug=True)