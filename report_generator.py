import ollama


def get_triage_level(label: str, confidence: float) -> tuple[str, str]:
    """Determine triage priority based on predicted label and confidence."""
    label_upper = label.upper()
    if label_upper == "PNEUMONIA":
        if confidence >= 0.85:
            return "HIGH", "High confidence pneumonia finding. Prompt clinical review recommended."
        elif confidence >= 0.60:
            return "MEDIUM", "Moderate confidence pneumonia finding. Standard priority review advised."
        else:
            return "LOW", "Low confidence finding. Manual radiologist review required."
    else:
        return "LOW", "Likely normal chest X-ray. Routine review as clinically indicated."


def generate_triage_report(
    label: str,
    confidence: float,
    model_name: str = "gemma3:4b",
) -> str:
    """Generate a structured, grounded educational triage report using Ollama."""
    triage_level, triage_note = get_triage_level(label, confidence)
    confidence_pct = f"{confidence * 100:.2f}%"

    prompt = f"""You are a medical AI triage assistant generating a brief EDUCATIONAL Radiology Triage Incident Report.

STRICT RULES:
- Use ONLY the facts provided below.
- Do NOT invent patient age, gender, name, blood work, CT scans, vitals, or medical history.
- Keep the report concise, structured, and clear.
- Include a clear disclaimer that this is an AI educational prototype and not a medical diagnosis.

PROVIDED MODEL OUTPUT:
- Classification: {label}
- Confidence Score: {confidence_pct}
- Triage Priority: {triage_level}
- Triage Note: {triage_note}

Format the report with these exact headings:
1. Summary of Finding
2. Triage Priority & Rationale
3. Recommended Next Steps
4. Educational Disclaimer
"""

    try:
        response = ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.2},
        )
        return response["message"]["content"]
    except Exception as e:
        return (
            f"### ⚠️ Could not connect to Ollama (`{model_name}`)\n\n"
            f"Error: `{e}`\n\n"
            f"**Fallback Rule-Based Summary:**\n"
            f"- **Classification:** {label}\n"
            f"- **Confidence Score:** {confidence_pct}\n"
            f"- **Triage Priority:** {triage_level}\n"
            f"- **Note:** {triage_note}\n\n"
            f"*Make sure Ollama is running (`ollama serve`) and `{model_name}` is pulled.*"
        )