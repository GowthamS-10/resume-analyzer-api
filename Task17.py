"""Run the fictional upload and rejection demo against the local Task 16 API."""
import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8016"
JOB = "Data Analyst. Required skills: Python, SQL, Tableau"


def demo(client):
    health = client.get("/health")
    health.raise_for_status()
    if health.json().get("provider") != "local":
        raise RuntimeError("This demo requires ANALYZER_PROVIDER=local. Restart Task16.py.")
    resume = ROOT / "demo-resume.txt"
    print("Job:", JOB)
    print("Resume:", resume.read_text(encoding="utf-8"), flush=True)
    logs = []
    for filename, content, mime, expected in [
        (resume.name, resume.read_bytes(), "text/plain", 200),
        ("unsupported.csv", b"name,skills\nMira,SQL", "text/csv", 415),
    ]:
        response = client.post("/analyze", data={"job_description": JOB},
                               files={"file": (filename, content, mime)})
        data = response.json()
        event = {"file": filename, "status": response.status_code,
                 "request_id": response.headers.get("x-request-id"), "result": data}
        print(json.dumps(event, indent=2), flush=True)
        if response.status_code != expected or not event["request_id"]:
            raise RuntimeError(f"Unexpected response for {filename}. Check the server log.")
        if expected == 200:
            if (data.get("candidate_name") != "Mira Rao" or data.get("score") != 67
                    or data.get("matched_skills") != ["Python", "SQL"]
                    or data.get("missing_skills") != ["Tableau"] or not data.get("reasoning")):
                raise RuntimeError("Compare the response with the sample resume and job.")
        elif not data.get("detail"):
            raise RuntimeError("Missing failure explanation.")
        logs.append(event)
    return {"job_description": JOB, "requests": logs}


if __name__ == "__main__":
    try:
        with httpx.Client(base_url=URL, timeout=150, trust_env=False) as client:
            results = demo(client)
    except httpx.ConnectError:
        raise SystemExit("Start Task16.py first, then rerun Task17.py.") from None
    except (httpx.HTTPError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Demo failed: {error}") from None
    output = ROOT / "Task17-output.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Both checks passed. Saved", output)
