"""
analyze_conversations.py

Pulls all user conversations from the past week from Supabase,
analyzes them using Claude, and outputs three files:

1. improvements.md   — bullet point list of things to improve
2. prompt_new.md     — updated system prompt based on improvements
3. report.md         — what changed between old and new prompt

Usage:
pip install anthropic supabase
python analyze_conversations.py

Config: create a config.json in the same directory:
{
  "ANTHROPIC_API_KEY": "sk-ant-...",
  "SUPABASE_URL":      "https://xxxx.supabase.co",
  "SUPABASE_KEY":      "eyJ..."
}
"""

import os
import json
from datetime import datetime, timedelta, timezone
from anthropic import Anthropic
from supabase import create_client

# ── CONFIG ────────────────────────────────────────────────────────────────────

def _load_config() -> dict:
    config_path = os.path.join(os.path.dirname(__file__), 'config.json')
    if not os.path.exists(config_path):
        print(f"ERROR: config.json not found at {config_path}")
        print("Create a config.json file with ANTHROPIC_API_KEY, SUPABASE_URL, SUPABASE_KEY")
        exit(1)
    with open(config_path) as f:
        return json.load(f)

_config = _load_config()

ANTHROPIC_API_KEY = _config.get('ANTHROPIC_API_KEY', '')
SUPABASE_URL      = _config.get('SUPABASE_URL', '')
SUPABASE_KEY      = _config.get('SUPABASE_KEY', '')

ANALYSIS_MODEL = 'claude-haiku-4-5-20251001'  # fast model for per-user analysis
PROMPT_MODEL   = 'claude-sonnet-4-5'           # stronger model for prompt rewrite + report
DAYS_BACK      = 7

OUTPUT_IMPROVEMENTS_MD  = 'improvements.md'
OUTPUT_PROMPT_MD        = 'prompt_new.md'
OUTPUT_REPORT_MD        = 'report.md'
OUTPUT_IMPROVEMENTS_TXT = 'improvements.txt'
OUTPUT_PROMPT_TXT       = 'prompt_new.txt'
OUTPUT_REPORT_TXT       = 'report.txt'

# ── CURRENT SYSTEM PROMPT ─────────────────────────────────────────────────────

GDRIVE_DOC_ID = '17EhGtLG_zzSkAJdTAPrM1JA6kF_fVq9SwOzcVwtd2fg'

def fetch_system_prompt_from_drive() -> str:
    """Fetch the current system prompt from Google Drive (plain text export)."""
    import urllib.request
    url = f"https://docs.google.com/document/d/{GDRIVE_DOC_ID}/export?format=txt"
    try:
        with urllib.request.urlopen(url) as response:
            content = response.read().decode('utf-8').strip()
        print("System prompt loaded from Google Drive.")
        return content
    except Exception as e:
        print(f"ERROR: Could not fetch system prompt from Google Drive: {e}")
        exit(1)

CURRENT_SYSTEM_PROMPT = fetch_system_prompt_from_drive()

# ── CLIENTS ───────────────────────────────────────────────────────────────────

client = Anthropic(api_key=ANTHROPIC_API_KEY)
db     = create_client(SUPABASE_URL, SUPABASE_KEY)

# ── FETCH CONVERSATIONS ───────────────────────────────────────────────────────

def fetch_conversations_past_week() -> dict:
    """
    Fetch all messages from the past week grouped by user_id.
    Returns: {user_id: [{'role': ..., 'content': ...}, ...]}
    """
    since = (datetime.now(timezone.utc) - timedelta(days=DAYS_BACK)).isoformat()
    try:
        res = (
            db.table('conversations')
            .select('telegram_id, role, content, turn, created_at')
            .gte('created_at', since)
            .order('created_at')
            .execute()
        )
    except Exception as e:
        print(f"ERROR fetching conversations: {e}")
        return {}

    grouped = {}
    for row in res.data:
        tid = row['telegram_id']
        if tid not in grouped:
            grouped[tid] = []
        grouped[tid].append({
            'role':    row['role'],
            'content': row['content'],
            'turn':    row['turn'],
        })

    print(f"Fetched {len(res.data)} messages across {len(grouped)} users")
    return grouped


def format_conversation(messages: list) -> str:
    """Format a list of messages into readable transcript."""
    lines = []
    for msg in messages:
        role = "Founder" if msg['role'] == 'user' else "Agent"
        lines.append(f"{role}: {msg['content']}")
    return "\n\n".join(lines)

# ── ANALYSIS CALLS ────────────────────────────────────────────────────────────

def analyze_single_user(user_id: int, messages: list) -> str:
    """Analyze one user's conversation and return raw observations."""
    transcript = format_conversation(messages)
    print(f"  Analyzing user {user_id} ({len(messages)} messages)...")

    resp = client.messages.create(
        model=ANALYSIS_MODEL,
        max_tokens=1500,
        system=(
            "You are analyzing a conversation between an AI business coaching agent and a founder. "
            "Your job is to identify specific weaknesses, missed opportunities, and areas where "
            "the agent's responses could be improved. Be critical and specific. "
            "Focus on: tone mismatches, missed emotional cues, questions that felt scripted, "
            "moments where the conversation lost momentum, unclear or generic responses, "
            "times the agent asked two questions instead of one, jargon used without explanation, "
            "missed edge cases, and any moment where the founder's energy dropped or disengaged. "
            "Be concrete — quote specific exchanges where possible."
        ),
        messages=[{
            "role": "user",
            "content": (
                f"Analyze this conversation transcript and identify everything that could be improved. "
                f"Be specific and critical.\n\n{transcript}"
            )
        }]
    )
    return resp.content[0].text.strip()


def synthesize_improvements(all_observations: list[str]) -> str:
    """Synthesize all per-user observations into a unified improvement list."""
    print("Synthesizing improvements across all users...")
    combined = "\n\n---\n\n".join(
        f"USER {i+1} OBSERVATIONS:\n{obs}"
        for i, obs in enumerate(all_observations)
    )

    resp = client.messages.create(
        model=PROMPT_MODEL,
        max_tokens=2000,
        system=(
            "You are synthesizing observations from multiple conversation analyses into a "
            "clear, actionable improvement list for an AI business coaching agent's system prompt. "
            "Group related issues together. Prioritize by frequency and impact. "
            "Be specific and actionable — each bullet should suggest what to change, not just what's wrong."
        ),
        messages=[{
            "role": "user",
            "content": (
                "Here are observations from analyzing multiple user conversations with the agent. "
                "Synthesize these into a clear bullet point list of improvements, grouped by theme, "
                "prioritized by impact. Each bullet should be specific and actionable.\n\n"
                + combined
            )
        }]
    )
    return resp.content[0].text.strip()


def generate_new_prompt(improvements: str) -> str:
    """Generate an updated system prompt based on the improvements."""
    print("Generating updated system prompt...")

    resp = client.messages.create(
        model=PROMPT_MODEL,
        max_tokens=4000,
        system=(
            "You are an expert prompt engineer specializing in conversational AI coaching agents. "
            "You will be given a current system prompt and a list of improvements. "
            "Your job is to rewrite the system prompt incorporating all the improvements "
            "while preserving the core identity, values, and structure of the original. "
            "Keep the 5-block structure. Do not remove anything that is working well. "
            "Only add, clarify, or strengthen based on the improvements. "
            "Match the tone and style of the original prompt exactly."
        ),
        messages=[{
            "role": "user",
            "content": (
                f"Here is the current system prompt:\n\n{CURRENT_SYSTEM_PROMPT}\n\n"
                f"---\n\n"
                f"Here are the improvements to incorporate:\n\n{improvements}\n\n"
                f"---\n\n"
                f"Write the updated system prompt incorporating these improvements. "
                f"Preserve the 5-block structure and overall style."
            )
        }]
    )
    return resp.content[0].text.strip()


def generate_report(improvements: str, new_prompt: str) -> str:
    """Generate a report of what changed between old and new prompt."""
    print("Generating change report...")

    resp = client.messages.create(
        model=PROMPT_MODEL,
        max_tokens=2000,
        system=(
            "You are documenting changes made to an AI system prompt. "
            "Your job is to produce a clear, structured report of what was changed, "
            "why it was changed, and what improvement it addresses. "
            "Be specific. Reference the actual text changes where possible."
        ),
        messages=[{
            "role": "user",
            "content": (
                f"Here is the original system prompt:\n\n{CURRENT_SYSTEM_PROMPT}\n\n"
                f"---\n\n"
                f"Here is the new system prompt:\n\n{new_prompt}\n\n"
                f"---\n\n"
                f"Here are the improvements that drove the changes:\n\n{improvements}\n\n"
                f"---\n\n"
                f"Write a structured report documenting what changed between the original and new prompt, "
                f"why each change was made, and which improvement it addresses. "
                f"Include a summary section at the top."
            )
        }]
    )
    return resp.content[0].text.strip()

# ── WRITE OUTPUT FILES ────────────────────────────────────────────────────────

def write_file(filename: str, content: str, folder: str = ''):
    path = os.path.join(folder, filename) if folder else filename
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"Written: {path}")

# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    print(f"\n{'='*60}")
    print(f"Conversation Analysis — Past {DAYS_BACK} Days")
    print(f"{'='*60}\n")

    if not ANTHROPIC_API_KEY or not SUPABASE_URL or not SUPABASE_KEY:
        print("ERROR: Missing credentials in config.json")
        return

    # 1. Fetch conversations
    grouped = fetch_conversations_past_week()
    if not grouped:
        print("No conversations found in the past week.")
        return

    # 2. Analyze each user
    print(f"\nAnalyzing {len(grouped)} user(s)...")
    all_observations = []
    for user_id, messages in grouped.items():
        if len(messages) < 2:
            print(f"  Skipping user {user_id} — too few messages ({len(messages)})")
            continue
        observation = analyze_single_user(user_id, messages)
        all_observations.append(observation)

    if not all_observations:
        print("No conversations had enough messages to analyze.")
        return

    # 3. Synthesize improvements
    print("\nSynthesizing...")
    improvements = synthesize_improvements(all_observations)

    # 4. Generate new prompt
    new_prompt = generate_new_prompt(improvements)

    # 5. Generate report
    report = generate_report(improvements, new_prompt)

    # 6. Write output files
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M')

    improvements_output = f"# Conversation Analysis — Improvements\n*Generated: {timestamp}*\n*Period: Past {DAYS_BACK} days | Users analyzed: {len(all_observations)}*\n\n---\n\n{improvements}"
    prompt_output       = f"# Updated System Prompt\n*Generated: {timestamp}*\n\n---\n\n{new_prompt}"
    report_output       = f"# Prompt Change Report\n*Generated: {timestamp}*\n\n---\n\n{report}"

    folder = datetime.now().strftime('%Y-%m-%d')
    os.makedirs(folder, exist_ok=True)
    print(f"\nWriting output files to folder: {folder}/")
    write_file(OUTPUT_IMPROVEMENTS_MD,  improvements_output, folder)
    write_file(OUTPUT_PROMPT_MD,        prompt_output,       folder)
    write_file(OUTPUT_REPORT_MD,        report_output,       folder)
    write_file(OUTPUT_IMPROVEMENTS_TXT, improvements_output, folder)
    write_file(OUTPUT_PROMPT_TXT,       prompt_output,       folder)
    write_file(OUTPUT_REPORT_TXT,       report_output,       folder)

    print(f"\n{'='*60}")
    print("Done.")
    print(f"  {folder}/{OUTPUT_IMPROVEMENTS_MD} / {OUTPUT_IMPROVEMENTS_TXT}")
    print(f"  {folder}/{OUTPUT_PROMPT_MD} / {OUTPUT_PROMPT_TXT}")
    print(f"  {folder}/{OUTPUT_REPORT_MD} / {OUTPUT_REPORT_TXT}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
