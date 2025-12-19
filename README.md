This project builds a lightweight interface with Streamlit that allows a user to interact with a Hugging Face model and browse a Hugging Face dataset.

Dataset
openai/gdpval
The app loads the `train` split and displays columns like:
task_id, sector, occupation, prompt, reference_files

Model
- Default model: `google/flan-t5-small` 
- The user can change the model id in the sidebar.

What the app does
1. Loads the GDPVal dataset (lightweight: limited number of rows).
2. Lets the user filter by sector, occupation, and keyword.
3. Shows details for a selected row (including the prompt).
4. Lets the user run a Hugging Face model on the selected prompt (or custom input).


