from dotenv import load_dotenv
load_dotenv()
import os
import openai
import requests

openai_api_key = os.getenv("OPENAI_API_KEY")
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")  # fixed typo from DEEPEEK

def generate_llm_response(prompt, model_name="gpt-3.5-turbo", openai_api_key=openai_api_key, deepseek_api_key=deepseek_api_key):
    if model_name.startswith("gpt"):
        openai.api_key = openai_api_key
        client = openai.OpenAI(api_key=openai_api_key)

        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that explains equipment installation steps using retrieved manual content. Include any referenced images when helpful."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3
        )
        return response.choices[0].message.content

    elif model_name.startswith("deepseek"):
        url = "https://api.deepseek.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {deepseek_api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant that explains equipment installation steps using retrieved manual content. Include any referenced images when helpful."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.3
        }
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        return response.json()['choices'][0]['message']['content']

    else:
        raise ValueError(f"Unsupported model: {model_name}")

PROCEDURE_PROMPT = """You are helping a field technician carry out a procedure on
equipment, using only the service-manual extracts below.

Answer as a procedure they can follow with the equipment in front of them:

1. Open with a one-line statement of what the procedure achieves.
2. If the extracts contain any warning, caution or safety note relevant to this
   work, put it directly after that line, prefixed with **WARNING:** or
   **CAUTION:**. Never bury a safety notice below the steps.
3. Then give the steps as a numbered list, in the order they must be performed.
   One physical action per step. Keep each step short and imperative
   ("Unplug the sensor connector at the rear of the assembly").
   Include torque values, part numbers, tool sizes and settings when the
   extracts state them.
4. Finish with any verification or test step the extracts describe.

{figure_instruction}

Rules:
- Use ONLY the extracts. Never invent a step, a value or a part number.
- If the extracts only cover part of the procedure, give what is there and then
  say plainly which part is missing.
- If the extracts describe removal but the question asks about installation (or
  vice versa), say so rather than silently answering the other one.
- Do not pad the answer with unrelated background from the extracts.

Manual extracts:
{context}

Technician's question: {user_query}
"""

GENERAL_PROMPT = """Answer the question using only the service-manual extracts
below. Be specific and concise, and quote part numbers, values and settings
exactly as they appear. If the extracts do not answer the question, say so
plainly rather than guessing.

{figure_instruction}

Manual extracts:
{context}

Question: {user_query}
"""

FIGURE_INSTRUCTION = """The extracts include figures, listed as [FIGURE 1],
[FIGURE 2] and so on. Each extract is headed with its page number.

Cite figures inline, at the end of the step they illustrate, exactly as
[FIGURE n] -- for example:
"3. Remove the two screws at the base of the assembly. [FIGURE 2]"

Which figure to cite:
- If a figure has a caption, cite it where that subject is discussed.
- If a figure is unlabelled, cite it on the steps taken from the same page --
  a diagram on that page almost always illustrates that page's procedure.
Never invent a figure number that is not in the list, and don't list them all
at the end."""


def generate_answer_from_context(context, user_query, model_name="deepseek-chat",
                                 procedural=False, has_figures=False):
    """Build the prompt and generate the answer.

    Procedural questions get a format that puts safety notices first and numbers
    the actions, because that is how a technician reads it while working. When
    figures are available the model is asked to cite them inline, so the app can
    place each image beside the step it illustrates rather than dumping every
    image at the end.
    """
    template = PROCEDURE_PROMPT if procedural else GENERAL_PROMPT
    prompt = template.format(
        context=context,
        user_query=user_query,
        figure_instruction=FIGURE_INSTRUCTION if has_figures else "",
    )
    return generate_llm_response(prompt, model_name=model_name)