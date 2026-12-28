import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "Linear.pkl", "rb") as f:
    model = pickle.load(f)

# name (same as in training), label, min, max, step, example
FIELDS = [
    ("Square_Footage", "Area (sq ft)", 100, 20000, "1", 2000),
    ("Num_Bedrooms", "Bedrooms", 0, 20, "1", 3),
    ("Num_Bathrooms", "Bathrooms", 0, 20, "1", 2),
    ("Year_Built", "Year built", 1900, 2026, "1", 2010),
    ("Lot_Size", "Lot size", 0, 100, "any", 2.5),
    ("Garage_Size", "Garage (cars)", 0, 10, "1", 1),
    ("Neighborhood_Quality", "Neighbourhood quality (1 to 10)", 1, 10, "1", 7),
]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>House Price Prediction</title>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;800&family=Figtree:wght@400;600&display=swap" rel="stylesheet">
<style>
  :root { --sky:#dce9f2; --ink:#14324a; --brick:#a8432a; --paper:#fff; --line:#b8ccda; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--sky); color:var(--ink); font:16px/1.5 Figtree, sans-serif; padding:32px 16px; }
  main { max-width:620px; margin:auto; }
  .roof { background:var(--brick); color:#fff; text-align:center; padding:92px 24px 20px;
          clip-path:polygon(50% 0, 100% 62%, 100% 100%, 0 100%, 0 62%); }
  h1 { margin:0; font:800 clamp(1.7rem,6vw,2.5rem)/1.15 "Bricolage Grotesque", sans-serif; }
  .house { background:var(--paper); padding:28px; border-bottom:10px solid var(--ink); }
  form { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  label { font-weight:600; display:flex; flex-direction:column; justify-content:flex-end; gap:6px; }
  input { width:100%; padding:11px; font:inherit; color:var(--ink); border:2px solid var(--line); border-radius:4px; }
  input:focus, button:focus-visible { outline:3px solid var(--brick); outline-offset:1px; }
  label:last-of-type, button { grid-column:1 / -1; }
  button { padding:14px; border:0; border-radius:4px; background:var(--ink); color:#fff; font:600 1.05rem Figtree, sans-serif; cursor:pointer; }
  button:hover { background:var(--brick); }
  .result, .error { margin-top:20px; padding:18px; text-align:center; border:2px dashed var(--brick); }
  .result strong { display:block; font:800 2.4rem "Bricolage Grotesque", sans-serif; overflow-wrap:anywhere; }
  @media (max-width:480px) { form { grid-template-columns:1fr; } .house { padding:20px; } }
</style>
</head>
<body>
<main>
  <header class="roof"><h1>House Price Prediction</h1></header>
  <section class="house">
    <form method="post">
      {% for name, label, low, high, step, example in fields %}
      <label>{{ label }}
        <input type="number" name="{{ name }}" min="{{ low }}" max="{{ high }}" step="{{ step }}"
               value="{{ values.get(name, example) }}" required>
      </label>
      {% endfor %}
      <button type="submit">Predict price</button>
    </form>
    {% if price %}<div class="result" role="status">Estimated price<strong>{{ price }}</strong></div>{% endif %}
    {% if error %}<div class="error" role="alert">{{ error }}</div>{% endif %}
  </section>
</main>
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    price = error = None
    if request.method == "POST":
        try:
            row = {}
            for name, label, low, high, *_ in FIELDS:
                value = float(request.form.get(name, ""))
                if not math.isfinite(value) or not low <= value <= high:
                    raise ValueError
                row[name] = value
            prediction = model.predict(pd.DataFrame([row]))[0]
            price = f"{prediction:,.0f}"
        except ValueError:
            error = "Please fill every box with a number inside its allowed range."
    return render_template_string(PAGE, fields=FIELDS, values=request.form, price=price, error=error)


if __name__ == "__main__":
    app.run(debug=False)
