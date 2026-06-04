"""Map the dataset's 470+ free-text job titles into ~13 broad sectors.

High-cardinality categoricals hurt Naive Bayes and KNN, so we collapse `job`
into a low-cardinality `job_category` using a keyword rule.
"""

CATEGORY_MAPPING = {
    "Healthcare": ["doctor", "nurse", "therapist", "surgeon", "psychiatrist", "pharmacist",
                   "physiotherapist", "optometrist", "podiatrist", "chiropodist", "osteopath",
                   "orthoptist", "radiographer", "health visitor", "paramedic", "immunologist",
                   "oncologist", "pathologist", "embryologist", "cytogeneticist", "biomedical",
                   "medical physicist", "clinical psychologist", "health physicist",
                   "nutritional therapist", "phytotherapist", "acupuncturist", "clinical biochemist"],
    "Engineering": ["engineer", "geologist", "surveyor", "architect", "naval architect",
                    "cartographer", "seismic interpreter", "mudlogger", "hydrogeologist"],
    "Education": ["teacher", "lecturer", "tutor", "professor", "education officer",
                  "learning mentor", "careers adviser", "careers information officer"],
    "Technology": ["programmer", "developer", "database administrator", "systems analyst",
                   "network engineer", "software engineer", "data scientist", "it consultant",
                   "it trainer"],
    "Creative Arts": ["designer", "artist", "illustrator", "animator", "producer", "editor",
                      "writer", "copywriter", "photographer", "musician", "music therapist",
                      "art therapist", "set designer", "exhibition designer", "visual merchandiser"],
    "Business & Finance": ["accountant", "financial adviser", "investment banker", "trader",
                           "tax adviser", "tax inspector", "chief financial officer",
                           "chief executive officer", "chief operating officer",
                           "chief strategy officer", "chief marketing officer",
                           "chief technology officer", "comptroller", "economist",
                           "management consultant", "marketing executive", "sales executive"],
    "Administration & Management": ["administrator", "manager", "secretary", "executive",
                                    "coordinator", "officer", "director", "chief of staff",
                                    "human resources", "company secretary", "records manager"],
    "Media & Communications": ["presenter", "broadcaster", "journalist", "public relations",
                               "advertising", "media planner", "media buyer", "broadcast engineer",
                               "communications"],
    "Science & Research": ["scientist", "researcher", "research scientist", "lexicographer",
                           "oceanographer", "pharmacologist", "toxicologist", "statistician",
                           "herpetologist", "geochemist"],
    "Environmental & Agriculture": ["environmental", "horticulturist", "arboriculturist",
                                    "ecologist", "fisheries officer", "animal technologist",
                                    "animal nutritionist", "plant breeder", "soil scientist",
                                    "agricultural consultant"],
    "Legal & Public Service": ["lawyer", "barrister", "solicitor", "probation officer",
                               "police officer", "firefighter", "immigration officer",
                               "civil service", "regulatory affairs", "trading standards officer",
                               "politician's assistant", "public affairs consultant"],
    "Hospitality & Retail": ["barista", "retail", "hotel manager", "public house manager",
                             "tour manager", "travel agency manager", "tourism officer",
                             "cabin crew", "air broker"],
    "Other": ["sub", "make", "copy", "dealer", "contractor"],
}


def assign_category(job: str) -> str:
    """Return the broad sector for a job title (keyword match, first hit wins)."""
    jl = str(job).lower()
    for category, keywords in CATEGORY_MAPPING.items():
        if any(k in jl for k in keywords):
            return category
    return "Other"
