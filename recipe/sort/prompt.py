SKELETON_USER_PROMPT_TEMPLATE = """Extract only the key reasoning steps verbatim from the reasoning. Do not paraphrase or summarize. Include intermediate calculations, dead ends, self-corrections, core intuitions. Keep only moments of uncertainty when natural. No extra explanation.

Reasoning: {solution}

Extracted reasoning:
"""

TEACHER_USER_PROMPT_TEMPLATE = """{problem}
Here is the thinking process to solve this problem:
{skeleton}
"""
