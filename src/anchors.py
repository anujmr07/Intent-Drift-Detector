# anchors.py
# ---------------------------------------------------------------------------
# Intent Anchor Sentences
# Each intent has a small set of representative sentences.
# The model encodes these at startup and uses them as reference embeddings.
# ---------------------------------------------------------------------------

INTENT_ANCHORS = {
    "interest": [
        "I am excited about the placement season",
        "I really want to get placed this year",
        "I want to crack a dream company",
        "I am confident about my preparation",
        "I want to start my career properly",
        "I am interested in software developer roles",
        "I am preparing hard for interviews",
        "I feel hopeful and positive about my chances",
        "I want a job",
        "looking forward to placements",
        "I am applying for roles",
        "tell me about jobs",
        "can I apply to this company",
        "I want to apply",
        "placements are starting",
        "I need a good package",
        "very interested in this opportunity"
    ],

    "information": [
        "how does the placement process work",
        "what are the selection rounds",
        "what is the eligibility criteria",
        "what is the CTC offered",
        "which companies are visiting campus",
        "what topics should I study for interviews",
        "what kind of questions are asked",
        "is the job onsite or remote",
    ],

    "comparison": [
        "should I choose a startup or an MNC",
        "which is better — salary or career growth",
        "product company versus service company",
        "should I take this offer or wait for a better one",
        "job versus higher studies which is better",
        "developer role or analyst role which to pick",
        "on campus or off campus which is easier",
        "am I lagging behind compared to others",
    ],

    "complaint": [
        "I am stressed and anxious about placements",
        "I am worried I will not get placed",
        "I keep getting rejected in interviews",
        "this placement process is exhausting",
        "packages offered are very low this year",
        "the placement cell is not helping at all",
        "I feel lost and helpless about my future",
        "I feel underprepared and doubtful of my skills",
    ],

    "decision": [
        "I have decided to accept the offer",
        "I will reject this offer and look elsewhere",
        "I am going to pursue higher studies",
        "I have made my final decision",
        "I am done with placements and moving on",
        "I will try off campus opportunities",
        "I am committing to this career path",
        "this is my final choice and I am moving forward",
    ],
}

INTENT_KEYWORDS = {
    "interest": ["excited", "apply", "want a job", "interested", "looking forward", "dream company", "package"],
    "information": ["what", "how", "eligibility", "ctc", "process", "where", "criteria", "rounds"],
    "comparison": ["vs", "versus", "or", "better", "compare", "startup", "mnc"],
    "complaint": ["stressed", "anxious", "rejected", "failed", "exhausting", "depressed", "help", "underprepared", "lost"],
    "decision": ["decided", "accept", "reject", "commit", "done", "final", "moving on"]
}
