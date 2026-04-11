import json
import random
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

class MockAPIHandler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        self.send_response(200)
        self.send_cors_headers()
        self.end_headers()

    def send_cors_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.send_header('Content-Type', 'application/json')

    def do_GET(self):
        if self.path == '/' or self.path == '/dashboard':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            try:
                base_dir = os.path.dirname(os.path.abspath(__file__))
                with open(os.path.join(base_dir, 'dashboard.html'), 'rb') as f:
                    self.wfile.write(f.read())
            except FileNotFoundError:
                self.wfile.write(b"dashboard.html not found.")
            return

        self.send_response(200)
        self.send_cors_headers()
        self.end_headers()

        if self.path == '/health':
            response = {"status": "healthy", "version": "1.0.0", "database": "MockDB", "models_loaded": 4}
        elif self.path == '/pipeline/status':
            response = {"status": "ready", "tables": {"sales_data": 192348, "weather_data": 45012, "trends_data": 8452, "features": 612450}}
        else:
            response = {"message": "Not Found"}
        
        self.wfile.write(json.dumps(response).encode('utf-8'))

    def do_POST(self):
        # Read the content length to get the body
        content_length = int(self.headers.get('Content-Length', 0))
        post_data = self.rfile.read(content_length)
        
        try:
            req_body = json.loads(post_data.decode('utf-8')) if post_data else {}
        except:
            req_body = {}

        self.send_response(200)
        self.send_cors_headers()
        self.end_headers()

        if self.path == '/train':
            models = req_body.get('models', ['xgboost'])
            items = req_body.get('max_items', 50)
            response = {
                "run_id": "run_" + str(random.randint(1000, 9999)),
                "models_trained": models,
                "items_trained": items,
                "duration_seconds": round(random.uniform(2.0, 15.0), 1)
            }
        elif self.path == '/forecast':
            horizon = req_body.get('horizon', 12)
            forecasts = []
            base = 200
            for i in range(horizon):
                date = f"W{i+1}"
                base_val = base + random.uniform(-20, 30)
                p50 = round(base_val, 2)
                p10 = round(base_val * 0.85, 2)
                p90 = round(base_val * 1.15, 2)
                forecasts.append({
                    "date": date, "point_forecast": p50, "p10": p10, "p50": p50, "p90": p90, "model": "ensemble"
                })
                base = base_val
            response = {"forecasts": forecasts, "run_id": "mock_fc_run", "models_used": req_body.get('models', [])}
        elif self.path == '/scenario':
            horizon = req_body.get('horizon', 8)
            forecasts = []
            base = 200
            for i in range(horizon):
                date = f"W{i+1}"
                # Add scenario bias
                base_val = base + random.uniform(10, 40)
                p50 = round(base_val, 2)
                forecasts.append({
                    "date": date, "point_forecast": p50, "p10": round(p50*0.85,2), "p50": p50, "p90": round(p50*1.15,2), "model": "scenario"
                })
            
            response = {
                "scenario_id": "sc_" + str(random.randint(1000, 9999)),
                "scenario_name": req_body.get("name", "Mock Scenario"),
                "impact": {
                    "total_baseline_demand": 1600,
                    "total_scenario_demand": 1850,
                    "absolute_change": 250,
                    "percentage_change": 15.6,
                    "avg_weekly_impact": 31.2
                },
                "forecasts": forecasts
            }
        elif self.path == '/insights':
            response = {
                "demand_explanation": "<p><strong>AI Insight:</strong> Demand has shown a steady upward trend overall. The latest forecasting inputs indicate that <em>recent promotional activity</em> and mild weather have combined to lift sales predictions by approximately 8.5% compared to the baseline seasonal norm.</p>",
                "trend_insights": "The 12-week moving average is sloping upwards in the high-volume store groups. Expect a slight dip in week 5 before demand catches back up.",
                "feature_importance": {
                    "price_index": 0.45,
                    "promotion_active": 0.28,
                    "temp_celsius": 0.12,
                    "lag_1": 0.10,
                    "day_of_week": 0.05
                }
            }
        else:
            response = {"message": "Not Found"}
        
        self.wfile.write(json.dumps(response).encode('utf-8'))

def run_server(port=8000):
    server_address = ('', port)
    httpd = HTTPServer(server_address, MockAPIHandler)
    url = f"http://localhost:{port}/"
    
    print(f"==================================================")
    print(f"🚀 ZERO-DEPENDENCY MOCK SERVER RUNNING ON PORT {port}")
    print(f"==================================================")
    print("This server bypasses the complex ML library compilation.")
    print(f"Opening your Dashboard automatically at: {url}")
    print("")
    print("👉 CLICK HERE TO OPEN DASHBOARD (if it didn't open automatically):")
    print(url)
    print("")
    
    # Automatically open default browser
    try:
        webbrowser.open_new_tab(url)
    except Exception:
        pass
    print("Press CTRL+C to quit.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        httpd.server_close()

if __name__ == '__main__':
    run_server()
