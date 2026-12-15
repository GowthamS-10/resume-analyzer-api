# Five-minute trainer demo

Open the API documentation, the fictional sample and a terminal in the project folder. Keep the saved response available to explain the output if inference is slow.

## 0:00–0:40 | Purpose

Show GET /health. “This tool checks a resume against a list of job requirements. It reports the evidence it found so a reviewer can check it. Today the model runs locally.”

## 0:40–1:40 | Upload

In Swagger, expand POST /analyze, select Try it out and choose multipart/form-data. Select demo-resume.txt as file, leave resume_text blank, and enter the following job description.

> Data Analyst. Required skills: Python, SQL, Tableau

Click Execute. Point to the three requirements while the request runs. Show the candidate's three listed skills in the file.

## 1:40–2:45 | Read the result

Show the 200 response. “Mira lists Python, SQL and Excel. Two of the three requirements appear. Two divided by three is 66.67%, rounded to 67. Excel earns no extra points because the job asks for Tableau. I would ask Mira about equivalent dashboard experience.”

Show the reasoning, token count and estimated cost. “The observed run used 223 tokens. The local API fee is zero. The machine still consumes resources.”

## 2:45–3:35 | Demonstrate a failure

Run `python Task17.py` using the configured interpreter. It uploads the sample again and then sends an unsupported CSV. Show HTTP 415 and read the message. “Use a PDF or UTF-8 TXT file with the correct extension.” Point to the request ID and show how to match it to the server log.

## 3:35–4:20 | Explain reliability

“Tests cover successful requests, rejected files, timeouts and invalid model JSON. On eight fictional resumes the revised prompt stopped the model from copying job-only skills into the resume. The API already filtered those errors. We need fresh examples to assess generalization.”

## 4:20–5:00 | Trainer questions

**Can it be wrong?** Yes. The phrase “I have never used Tableau” still contains Tableau. Check the original sentence, verify qualifications and let the candidate clarify missing information.

**How do you stop bias?** We cannot guarantee zero bias. Define job-related criteria before scoring, check synonyms and accessible formats, compare errors across groups when appropriate, and require a person to review decisions. Allow corrections and investigate recurring errors.
