"""Official UPSC CSE Prelims & Mains (GS1-GS4) syllabus reference for topic classification."""

from pathlib import Path

GS_FOLDERS: dict[str, str] = {
    "GS1": "GS1",
    "GS2": "GS2",
    "GS3": "GS3",
    "GS4": "GS4",
    "Prelims": "Prelims",
}

UPSC_SYLLABUS_REFERENCE = """
UPSC CSE SYLLABUS CLASSIFICATION GUIDE:

1. GS1 (General Studies I):
   - Indian Heritage & Culture (Art forms, Literature, Architecture from ancient to modern times)
   - Modern Indian History (18th century to present, Freedom Struggle, Post-independence consolidation)
   - History of the World (Industrial revolution, world wars, redrawal of national boundaries, decolonization)
   - Salient features of Indian Society, Diversity of India, Role of women, Population, Poverty, Urbanization, Globalization, Social empowerment, Communalism, Regionalism, Secularism
   - Physical Geography, Distribution of key natural resources, Geophysical phenomena (earthquakes, cyclones, climate)

2. GS2 (General Studies II):
   - Indian Constitution (historical underpinnings, evolution, features, amendments, basic structure)
   - Parliament & State Legislatures, Executive, Judiciary, Federalism, Separation of Powers, Dispute Redressal
   - Constitutional & Statutory/Regulatory Bodies, Governance, Transparency, Accountability, E-governance, Citizens Charters
   - Welfare schemes for vulnerable sections, Health, Education, Human Resources, Poverty & Hunger, Role of NGOs/SHGs
   - International Relations: India and neighborhood, Bilateral/Regional/Global groupings, Effect of policies on India's interests, Indian Diaspora, Important International Institutions

3. GS3 (General Studies III):
   - Indian Economy: Planning, Growth, Development, Employment, Budgeting, Inclusive Growth, Government Budgeting
   - Agriculture: Major crops, Irrigation, E-technology, MSP, Subsidies, PDS, Food Processing, Land Reforms
   - Infrastructure (Energy, Ports, Roads, Airports, Railways), Investment Models, Liberalization
   - Science & Technology: Developments, Indigenization, IT, Space, Computers, Robotics, Nano-tech, Bio-tech, IPR
   - Environment & Ecology: Conservation, Environmental Pollution & Degradation, EIA, Biodiversity, Climate Change
   - Disaster & Disaster Management
   - Internal Security: Extremism, Cyber Security, Money Laundering, Border Management, Security Forces

4. GS4 (General Studies IV):
   - Ethics & Human Interface, Attitude, Aptitude & Foundational Values for Civil Service
   - Emotional Intelligence, Moral Thinkers, Public/Civil Service Values, Probity in Governance, Case Studies

5. Prelims (Facts-in-News / Prelims-Specific):
   - Species in News, National Parks / Ramsar Sites / Biosphere Reserves, Places in News / Maps
   - Indices & Reports, Military Exercises, Awards, GI Tags, Important Days, Constitutional/Statutory Trivia
""".strip()


def normalize_gs_paper(raw: str) -> str:
    """Normalize any GS label to one of GS1, GS2, GS3, GS4, or Prelims."""
    val = (raw or "").strip().upper()
    if "GS1" in val or "GS 1" in val or "GS-1" in val:
        return "GS1"
    if "GS2" in val or "GS 2" in val or "GS-2" in val:
        return "GS2"
    if "GS3" in val or "GS 3" in val or "GS-3" in val:
        return "GS3"
    if "GS4" in val or "GS 4" in val or "GS-4" in val:
        return "GS4"
    return "Prelims"


def get_syllabus_reference(vault_path: Path | None = None) -> str:
    """Load SYLLABUS.md from the Obsidian vault when available, else use built-in reference."""
    if vault_path is not None:
        syllabus_file = vault_path / "SYLLABUS.md"
        if syllabus_file.exists():
            text = syllabus_file.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                return f"UPSC CSE SYLLABUS (from SYLLABUS.md):\n{text}"
    return UPSC_SYLLABUS_REFERENCE


DEFAULT_VAULT_INDEX_LINKS: list[str] = [
    "GS 1-ART&CULTURE",
    "GS 1-GEOGRAPHY",
    "GS 1-SOCIETY",
    "GS 2 -IR",
    "GS 2 -SCHEMES",
    "GS 2-GOVERNANCE",
    "GS 2-POLITY",
    "GS 2-SOCIAL JUSTICE",
    "GS 3-DISASTER MANAGEMENT",
    "GS 3-ECONOMY",
    "GS 3-ENVIRONMENT",
    "GS 3-INTERNAL SECURITY",
    "GS 3-SCIENCE&TECH",
    "GS 4 - ETHICS",
    "AGRICULTURE",
    "AI",
    "HEALTHCARE",
    "INFRASTRUCTURE",
    "PRE-ART&CULTURE",
    "PRE-ECONOMY",
    "PRE-ENVIRONMENT",
    "PRE-FACTS",
    "PRE-GEOGRAPHY",
    "PRE-IR",
    "PRE-MAPPING",
    "PRE-MODERNHISTORY",
    "PRE-POLITY",
    "PRE-SCI&TECH",
    "SPECIES IN NEWS",
]


def discover_vault_index_links(vault_path: Path | None = None) -> list[str]:
    """Discover existing index note names from 3 MAINS INDEX and 4 PRELIMS INDEX."""
    if vault_path is None:
        return DEFAULT_VAULT_INDEX_LINKS
    discovered: list[str] = []
    for folder in ("3 MAINS INDEX", "4 PRELIMS INDEX"):
        idx_dir = vault_path / folder
        if idx_dir.exists():
            for md_file in sorted(idx_dir.rglob("*.md")):
                discovered.append(md_file.stem)
    return discovered or DEFAULT_VAULT_INDEX_LINKS
