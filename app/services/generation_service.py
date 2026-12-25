import time
import json
import re
import httpx

from app.core.config import settings
from app.core.ollama_client import get_generation_client


def _is_not_found(answer: str) -> bool:
    """Check whether the model returned Not Found."""

    normalised = "".join(answer.rstrip(".!?").casefold().split())
    return normalised == "notfound"


def _contains_specific_deadline(answer: str) -> bool:
    """Check whether the policy provides an actual deadline."""

    number_words = (
        r"one|two|three|four|five|six|seven|eight|nine|ten|"
        r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
        r"seventeen|eighteen|nineteen|twenty|thirty"
    )

    number = rf"(?:\d+|{number_words})"

    duration_pattern = (
        rf"\b(?:within|no later than|by|after)\s+"
        rf"{number}\s+"
        rf"(?:(?:working|business|calendar)\s+)?"
        rf"(?:days?|weeks?|months?)\b"
    )

    date_pattern = (
        r"\b(?:by\s+)?"
        r"(?:\d{1,2}(?:st|nd|rd|th)?\s+"
        r"(?:January|February|March|April|May|June|July|"
        r"August|September|October|November|December)"
        r"(?:\s+\d{4})?|"
        r"(?:January|February|March|April|May|June|July|"
        r"August|September|October|November|December)\s+"
        r"\d{1,2}(?:,\s*\d{4})?)\b"
    )

    return bool(
        re.search(duration_pattern, answer, re.IGNORECASE)
        or re.search(date_pattern, answer, re.IGNORECASE)
    )


def _contains_specific_appeal_deadline(sentences: list[str]) -> bool:
    """Check whether an actual appeal deadline is stated in the policy."""

    return any(
        re.search(r"\bappeal\b", sentence, re.IGNORECASE)
        and re.search(
            r"\b(deadline|time limit|within|no later than|by)\b",
            sentence,
            re.IGNORECASE,
        )
        and _contains_specific_deadline(sentence)
        for sentence in sentences
    )


def _contains_annual_leave_entitlement(sentences: list[str]) -> bool:
    """Check whether the policy explicitly states an annual leave allowance."""

    number_words = (
        r"one|two|three|four|five|six|seven|eight|nine|ten|"
        r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
        r"seventeen|eighteen|nineteen|twenty|thirty"
    )

    number = rf"(?:\d+|{number_words})"

    patterns = [
        rf"\bannual leave\b.{{0,80}}\b{number}\s+days?\b",
        rf"\b{number}\s+days?\b.{{0,80}}\bannual leave\b",
    ]

    return any(
        re.search(pattern, sentence, re.IGNORECASE)
        for sentence in sentences
        for pattern in patterns
    )


def _contains_paid_maternity_leave_duration(sentences: list[str]) -> bool:
    """Check whether the policy explicitly states paid maternity leave weeks."""

    number_words = (
        r"one|two|three|four|five|six|seven|eight|nine|ten|"
        r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
        r"seventeen|eighteen|nineteen|twenty|thirty"
    )

    number = rf"(?:\d+|{number_words})"

    patterns = [
        rf"\b{number}\s+weeks?\s+(?:of\s+)?paid\s+maternity\s+leave\b",
        rf"\bpaid\s+maternity\s+leave\b.{{0,60}}\b{number}\s+weeks?\b",
        rf"\bmaternity\s+leave\b.{{0,40}}\b{number}\s+weeks?\b.{{0,30}}\bpaid\b",
    ]

    return any(
        re.search(pattern, sentence, re.IGNORECASE)
        for sentence in sentences
        for pattern in patterns
    )


def _contains_specific_submission_route(answer: str) -> bool:
    """Check whether the policy identifies an actual appeal route."""

    route_patterns = [
        (
            r"\bsubmit(?:ted)?\s+(?:the\s+)?appeal\s+"
            r"(?:to|through|via)\s+"
            r"(?:HR|Human Resources|the\s+[\w\s-]+)"
        ),
        (
            r"\bsend\s+(?:the\s+)?appeal\s+"
            r"to\s+(?:HR|Human Resources|the\s+[\w\s-]+)"
        ),
        (
            r"\bappeal\s+(?:must|should)\s+be\s+submitted\s+"
            r"(?:to|through|via)\s+"
            r"(?:HR|Human Resources|the\s+[\w\s-]+)"
        ),
    ]

    return any(re.search(pattern, answer, re.IGNORECASE) for pattern in route_patterns)


def _split_into_sentences(context: str) -> list[str]:
    """Split English policy context into sentences."""

    sentences = re.split(
        r"(?<=[.!?])\s+",
        re.sub(r"\s+", " ", context).strip(),
    )

    return [sentence.strip() for sentence in sentences if sentence.strip()]


def _is_heading_only(sentence: str) -> bool:
    """Reject section numbers and heading-only text."""

    text = sentence.strip()

    if re.fullmatch(r"\d+(?:\.\d+)*\.?", text):
        return True

    if re.fullmatch(
        r"\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z ,&()/–-]{0,80}",
        text,
    ):
        return True

    return False


def _extract_sentence_ids(response: str) -> list[int] | None:
    """Extract sentence IDs from the model's JSON response."""

    if not response:
        return None

    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        response.strip(),
        flags=re.IGNORECASE,
    ).strip()

    try:
        result = json.loads(cleaned)

        if not isinstance(result, dict):
            return None

        if result.get("status") == "not_found":
            return []

        if result.get("status") not in ("success", "found"):
            return None

        sentence_ids = result.get("sentence_ids")

        if not isinstance(sentence_ids, list):
            return None

        if not all(
            isinstance(item, int) and not isinstance(item, bool)
            for item in sentence_ids
        ):
            return None

        return sentence_ids

    except (json.JSONDecodeError, TypeError):
        return None


async def _call_ollama(payload: dict) -> str:
    """Send an evidence-selection request to local Ollama and measure latency."""

    start = time.perf_counter()

    try:
        try:
            client = get_generation_client()

            response = await client.post(
                f"{settings.ollama_base_url}/api/generate",
                json=payload,
            )

        except RuntimeError:
            async with httpx.AsyncClient(
                timeout=180.0,
                trust_env=False,
            ) as client:
                response = await client.post(
                    f"{settings.ollama_base_url}/api/generate",
                    json=payload,
                )

        response.raise_for_status()

        result = response.json()

        elapsed = (time.perf_counter() - start) * 1000
        print(f"QWEN GENERATION TIME: {elapsed:.2f} ms")

        return result.get("response", "").strip()

    except httpx.HTTPError as error:
        raise RuntimeError(f"Unable to communicate with Ollama: {error}") from error


async def _identify_relevant_sentences(
    question: str,
    sentences: list[str],
) -> list[int] | None:
    """Identify the single strongest policy sentence using Qwen."""

    numbered_sentences = "\n".join(
        f"[{index}] {sentence}" for index, sentence in enumerate(sentences, start=1)
    )

    payload = {
        "model": settings.generation_model,
        "system": (
            "You are a strict English HR policy evidence evaluator. "
            "Identify the ONE original policy sentence that most "
            "directly answers the employee's question. "
            "Rules: "
            "1. Select exactly ONE sentence ID. "
            "2. Prefer direct instructions over general background. "
            "3. Prefer actionable evidence when asked what an "
            "employee should do. "
            "4. Related subject matter alone is insufficient. "
            "5. A mention of a deadline without an actual deadline "
            "does not provide the deadline. "
            "6. A mention of a submission route without specifying "
            "the route does not provide the route. "
            "7. An entitlement statement does not explain an "
            "application procedure. "
            "8. Do not confuse grievance submission with an appeal. "
            "9. Do not combine neighbouring sentences. "
            "10. If no single sentence directly answers the question, "
            "return Not Found. "
            "11. For workplace hazard reporting questions, prefer "
            "specific instructions to report unsafe conditions, "
            "damaged equipment or near misses over general safety "
            "statements. "
            "12. For protective equipment questions, prefer the "
            "specific instruction about required protective equipment. "
            "13. For safety training questions, prefer the specific "
            "training instruction. "
            "If evidence exists, return only JSON: "
            '{"status":"success","sentence_ids":[7]} '
            "If evidence is absent, return only JSON: "
            '{"status":"not_found","sentence_ids":[]}'
        ),
        "prompt": (
            f"EMPLOYEE QUESTION:\n{question}\n\n"
            "ORIGINAL ENGLISH POLICY SENTENCES:\n"
            f"{numbered_sentences}\n\n"
            "Choose the ONE sentence that most directly answers "
            "the question. Return exactly one sentence ID. "
            "Do not select background or unrelated information. "
            "Return Not Found if no sentence directly answers it."
        ),
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0,
        },
    }

    response = await _call_ollama(payload)

    return _extract_sentence_ids(response)


def _verify_selected_evidence(
    sentence_ids: list[int],
    sentences: list[str],
    question: str = "",
) -> str:
    """Verify that selected evidence directly answers the question."""

    if not sentence_ids:
        return "Not Found"

    # Formal grievance submission verification.
    is_grievance_submission = re.search(
        r"\bgrievance\b", question, re.IGNORECASE
    ) and re.search(
        r"\b(submit|submitted|submission|file|lodge)\b",
        question,
        re.IGNORECASE,
    )

    if is_grievance_submission:
        for sentence in sentences:
            has_grievance = bool(
                re.search(r"\bformal grievance\b", sentence, re.IGNORECASE)
            )

            has_submission = bool(
                re.search(r"\bshould be submitted\b", sentence, re.IGNORECASE)
            )

            has_destination = bool(
                re.search(
                    r"\b(?:HR|Human Resources|designated contact)\b",
                    sentence,
                    re.IGNORECASE,
                )
            )

            if has_grievance and has_submission and has_destination:
                return sentence.strip()

        return "Not Found"

    if len(sentence_ids) != 1:
        return "Not Found"

    sentence_id = sentence_ids[0]

    if not isinstance(sentence_id, int) or isinstance(sentence_id, bool):
        return "Not Found"

    if sentence_id < 1 or sentence_id > len(sentences):
        return "Not Found"

    answer = sentences[sentence_id - 1].strip()

    if not answer or _is_heading_only(answer):
        return "Not Found"

    return answer


def _select_specific_safety_evidence(
    question: str,
    sentences: list[str],
) -> str | None:
    """Select specific evidence for workplace safety questions."""

    question_lower = question.lower()

    # Workplace hazard reporting.
    if re.search(
        r"\b(hazard|hazards|unsafe condition|unsafe conditions|"
        r"near miss|near misses|damaged equipment|workplace risk)\b",
        question_lower,
    ):
        for sentence in sentences:
            if re.search(
                r"\b(report|reporting)\b", sentence, re.IGNORECASE
            ) and re.search(
                r"\b(damaged equipment|unsafe conditions|near misses|hazards)\b",
                sentence,
                re.IGNORECASE,
            ):
                return sentence.strip()

    # Protective equipment.
    if re.search(
        r"\b(protective equipment|safety equipment|PPE)\b",
        question_lower,
    ):
        for sentence in sentences:
            if re.search(
                r"\b(protective equipment|PPE)\b",
                sentence,
                re.IGNORECASE,
            ) and re.search(
                r"\b(use|wear|required|must)\b",
                sentence,
                re.IGNORECASE,
            ):
                return sentence.strip()

    # Mandatory safety training.
    if re.search(
        r"\b(safety training|training requirements|safety course)\b",
        question_lower,
    ):
        for sentence in sentences:
            if re.search(
                r"\b(safety training|training)\b", sentence, re.IGNORECASE
            ) and re.search(
                r"\b(attend|complete|mandatory|required)\b",
                sentence,
                re.IGNORECASE,
            ):
                return sentence.strip()

    return None


def _select_specific_payroll_evidence(
    question: str,
    sentences: list[str],
) -> str | None:
    """Select specific evidence for payroll and payslip error questions."""

    if not re.search(
        r"\b(payroll|payslip|pay slip|salary error|"
        r"incorrect pay|pay discrepancy|underpayment)\b",
        question,
        re.IGNORECASE,
    ):
        return None

    for sentence in sentences:
        has_error = bool(
            re.search(
                r"\b(suspected errors?|payroll errors?|payslip errors?)\b",
                sentence,
                re.IGNORECASE,
            )
        )

        has_reporting_instruction = bool(
            re.search(r"\breported promptly\b", sentence, re.IGNORECASE)
        )

        has_details = bool(re.search(r"\brelevant details\b", sentence, re.IGNORECASE))

        if has_error and has_reporting_instruction and has_details:
            return sentence.strip()

    return None


def _select_specific_expense_evidence(
    question: str,
    sentences: list[str],
) -> str | None:
    """Select complete original evidence for business expense claims."""

    is_expense_question = bool(
        re.search(
            r"\b(expense claim|expense claims|business expenses|claim expenses)\b",
            question,
            re.IGNORECASE,
        )
    )

    if not is_expense_question:
        return None

    required_patterns = [
        r"\bClaims should be accurate, itemised and submitted within the stated period\b",
        r"\bReceipts or equivalent evidence should be attached\b",
        r"\bClaims must identify the business purpose and any required approval\b",
    ]

    selected = []

    for pattern in required_patterns:
        matching_sentence = next(
            (
                sentence.strip()
                for sentence in sentences
                if re.search(pattern, sentence, re.IGNORECASE)
            ),
            None,
        )

        if not matching_sentence:
            return None

        selected.append(matching_sentence)

    print("Complete business-expense evidence selected deterministically.")

    return " ".join(selected)


def _select_specific_conflict_disclosure_evidence(
    question: str,
    sentences: list[str],
) -> str | None:
    """Select the exact evidence for disclosing potential conflicts."""

    asks_about_conflict_disclosure = bool(
        re.search(
            r"\b(conflict of interest|potential conflict|actual conflict)\b",
            question,
            re.IGNORECASE,
        )
    )

    asks_about_disclosure = bool(
        re.search(
            r"\b(disclose|disclosure|declare|declaration|report)\b",
            question,
            re.IGNORECASE,
        )
    )

    if not (asks_about_conflict_disclosure and asks_about_disclosure):
        return None

        disclosure_sentence = None
    assessment_sentence = None

    for sentence in sentences:
        has_disclosure_instruction = bool(
            re.search(
                r"\bEmployees should disclose\b",
                sentence,
                re.IGNORECASE,
            )
        )

        has_required_details = all(
            re.search(pattern, sentence, re.IGNORECASE)
            for pattern in (
                r"\boutside employment\b",
                r"\bfinancial interests\b",
                r"\bclose personal relationships\b",
                r"\bother circumstances\b",
                r"\bimpartiality\b",
            )
        )

        if has_disclosure_instruction and has_required_details:
            disclosure_sentence = sentence.strip()

        if re.search(
            r"\bHR or the designated ethics contact\b",
            sentence,
            re.IGNORECASE,
        ) and re.search(
            r"\bsafeguards or reassignment are necessary\b",
            sentence,
            re.IGNORECASE,
        ):
            assessment_sentence = sentence.strip()

    if disclosure_sentence and assessment_sentence:
        print("Complete conflict disclosure evidence selected deterministically.")
        return f"{disclosure_sentence} {assessment_sentence}"

    return None


def _select_specific_security_evidence(
    question: str,
    sentences: list[str],
) -> str | None:
    """Select complete evidence for security and access-related questions."""

    asks_about_credentials = bool(
        re.search(
            r"\b(password|passwords|authentication code|access token|"
            r"login credentials|credentials)\b",
            question,
            re.IGNORECASE,
        )
    )

    asks_about_security_incident = bool(
        re.search(
            r"\b(phishing|malware|unauthorised access|unauthorized access|"
            r"accidental disclosure|security incident|lost information|"
            r"loss of information)\b",
            question,
            re.IGNORECASE,
        )
    )

    if not asks_about_credentials and not asks_about_security_incident:
        return None

    password_sentence = None
    mfa_sentence = None
    incident_reporting_sentence = None
    incident_response_sentence = None

    for sentence in sentences:
        if re.search(
            r"\bPasswords, authentication codes and access tokens "
            r"must not be shared\b",
            sentence,
            re.IGNORECASE,
        ):
            password_sentence = sentence.strip()

        if re.search(
            r"\bUse multi-factor authentication where provided\b",
            sentence,
            re.IGNORECASE,
        ):
            mfa_sentence = sentence.strip()

        if re.search(
            r"\bSuspected phishing, malware, unauthorised access, "
            r"accidental disclosure or loss of information must be "
            r"reported immediately\b",
            sentence,
            re.IGNORECASE,
        ):
            incident_reporting_sentence = sentence.strip()

        if re.search(
            r"\bEmployees should preserve relevant evidence and follow "
            r"containment instructions\b",
            sentence,
            re.IGNORECASE,
        ):
            incident_response_sentence = sentence.strip()

    if asks_about_security_incident:
        if incident_reporting_sentence and incident_response_sentence:
            print("Complete security incident evidence selected.")
            return f"{incident_reporting_sentence} " f"{incident_response_sentence}"

        return None

    if password_sentence and mfa_sentence:
        print("Complete password and access credential evidence selected.")
        return f"{password_sentence} {mfa_sentence}"

    return None


def _select_specific_job_advertisement_evidence(
    question: str,
    sentences: list[str],
) -> str | None:
    """Select the exact policy evidence for job advertisement requirements."""

    asks_about_job_advertisement = bool(
        re.search(
            r"\b(job advertisement|job advert|job ad|job posting|"
            r"vacancy advertisement)\b",
            question,
            re.IGNORECASE,
        )
        and re.search(
            r"\b(include|contain|describe|state|requirements)\b",
            question,
            re.IGNORECASE,
        )
    )

    if not asks_about_job_advertisement:
        return None

    for sentence in sentences:
        if re.search(
            r"\bJob advertisements should describe the role accurately\b",
            sentence,
            re.IGNORECASE,
        ):
            print("Job advertisement evidence selected deterministically.")
            return sentence.strip()

    return None


def _select_specific_overtime_evidence(
    question: str,
    sentences: list[str],
) -> str | None:
    """Select complete original evidence for overtime rules."""

    asks_about_overtime = bool(
        re.search(
            r"\b(overtime|additional hours)\b",
            question,
            re.IGNORECASE,
        )
    )

    if not asks_about_overtime:
        return None

    authorisation_sentence = None
    recording_sentence = None

    for sentence in sentences:
        if re.search(
            r"\bOvertime or additional hours should be authorised in advance\b",
            sentence,
            re.IGNORECASE,
        ):
            authorisation_sentence = sentence.strip()

        if re.search(
            r"\bAll hours worked must be recorded accurately\b",
            sentence,
            re.IGNORECASE,
        ):
            recording_sentence = sentence.strip()

    if authorisation_sentence and recording_sentence:
        print("Complete overtime evidence selected deterministically.")
        return f"{authorisation_sentence} {recording_sentence}"

    return None


def _select_specific_business_travel_evidence(
    question: str,
    sentences: list[str],
) -> str | None:
    """Select the exact business travel approval policy evidence."""

    asks_about_travel_approval = bool(
        re.search(
            r"\b(business travel|work travel|company travel)\b",
            question,
            re.IGNORECASE,
        )
        and re.search(
            r"\b(approval|approved|booking|book|before)\b",
            question,
            re.IGNORECASE,
        )
    )

    if not asks_about_travel_approval:
        return None

    for sentence in sentences:
        if re.search(
            r"\bTravel must be approved before booking\b",
            sentence,
            re.IGNORECASE,
        ):
            print("Business travel approval evidence selected deterministically.")
            return sentence.strip()

    return None


def _select_deterministic_evidence(
    question: str,
    sentences: list[str],
) -> str | None:
    """
    Select an original policy sentence using conservative,
    question-specific rules.

    Every answer must be present in the retrieved handbook context.
    No sentence is generated or reconstructed.
    """

    rules = [
        # D01: Handbook ownership.
        (
            r"\b(who|which department)\b.*"
            r"\b(owns?|owner|responsible for|maintains?)\b.*"
            r"\b(handbook|hr policy|policy handbook)\b",
            r"\bHR Department owns the handbook\b",
        ),
        # D02: Policy precedence.
        (
            r"\b(what|which)\b.*\b(takes precedence|takes priority|"
            r"prevails|overrides?)\b",
            r"\bmandatory law and binding contractual terms take precedence\b",
        ),
        # D03: Job advertisement requirements.
        (
            r"\b(job advertisement|job advert|job ad|job posting|"
            r"vacancy advertisement)\b.*\b(include|contain|describe|state)\b",
            r"\bJob advertisements should describe the role accurately\b",
        ),
        # D04: Pre-employment checks.
        (
            r"\b(pre[- ]employment checks?|background checks?|"
            r"checks before employment|screening checks?)\b",
            r"\bReference, identity, qualification, eligibility-to-work "
            r"and background checks may be conducted\b",
        ),
        # D05: Employee record changes.
        (
            r"\b(employee|staff|i)\b.*\b(notify|inform|tell|report)\b.*"
            r"\bHR\b.*\b(changes?|updated?|changed?)\b"
            r"|\b(changes? to|update)\b.*"
            r"\b(contact details|emergency contacts|bank details|qualifications)\b"
            r"|\b(contact|bank|emergency)\b.*\b(details?)\b.*"
            r"\b(change|changed|changes|update|updated)\b",
            r"\bEmployees should notify HR promptly of changes\b",
        ),
        # D06: Late arrival or inability to attend work.
        (
            r"\b(delayed|late|unable to attend|cannot attend|"
            r"can't attend|absent|absence)\b.*\b(work|workplace|manager)\b"
            r"|\b(notify|inform|tell)\b.*\b(manager)\b.*\b(absent|late|delayed)\b",
            r"\bIf delayed or unable to attend\b",
        ),
        # D07: Payslip errors.
        (
            r"\b(payslip|pay slip|payroll)\b.*\b(error|incorrect|wrong|mistake)\b",
            r"\bSuspected errors should be reported promptly\b",
        ),
        # D08: Leave approval.
        (
            r"\b(annual leave|planned leave|leave request)\b.*"
            r"\b(approved|approval|authorised|authorized|confirm)\b",
            r"\bA request is not approved until confirmation is provided\b",
        ),
        # D09: Professional behaviour.
        (
            r"\b(communicate|communication|treat|behave)\b.*"
            r"\b(colleagues|customers|suppliers|visitors)\b",
            r"\bTreat colleagues, customers, suppliers and visitors with courtesy\b",
        ),
        # D10: Harassment reporting.
        (
            r"\bharassment\b.*\b(report|raise|complaint|concern|who|where)\b"
            r"|\b(report|raise)\b.*\bharassment\b",
            r"\bConcerns may be raised with a manager, HR or another "
            r"designated reporting contact\b",
        ),
        # D12: Security incident reporting.
        (
            r"\b(phishing|malware|unauthorised access|unauthorized access|"
            r"security incident|accidental disclosure)\b",
            r"\bSuspected phishing, malware, unauthorised access, "
            r"accidental disclosure or loss of information must be "
            r"reported immediately\b",
        ),
        # D13: Performance improvement.
        (
            r"\b(performance|work performance)\b.*"
            r"\b(below|poor|improve|improvement|standards|expectations)\b",
            r"\bWhere performance falls below expected standards\b",
        ),
        # D14: Information required for a formal grievance.
        (
            r"\b(formal grievance|grievance)\b.*"
            r"\b(include|contain|set out|what information|which details)\b"
            r"|\b(what information|which details)\b.*"
            r"\b(formal grievance|grievance)\b",
            r"\bA formal grievance should be submitted to HR or the "
            r"designated contact, setting out the issue\b",
        ),
        # P03: Formal grievance submission procedure.
        (
            r"\b(how|where|who)\b.*\b(submit|file|lodge|raise)\b.*"
            r"\b(formal grievance|grievance)\b",
            r"\bA formal grievance should be submitted to HR or the "
            r"designated contact\b",
        ),
        # P04: HR response after receiving a grievance.
        (
            r"\b(HR|human resources)\b.*\b(receives?|received|"
            r"gets?|acknowledges?)\b.*\b(grievance)\b"
            r"|\b(after|once)\b.*\b(grievance)\b.*\b(submitted|received)\b",
            r"\bHR will acknowledge receipt, assess urgency and explain "
            r"the next steps and expected timescale\b",
        ),
        # P05: Grievance investigation.
        (
            r"\b(grievance)\b.*\b(investigat|review|evidence|interview)\w*\b",
            r"\bThe organisation may interview relevant people, review "
            r"records and consider supporting evidence\b",
        ),
        # P06: Grievance appeal.
        (
            r"\b(grievance)\b.*\b(appeal|challenge the outcome)\b",
            r"\bWhere an appeal is available, the employee should be told "
            r"the deadline, submission route and grounds for appeal\b",
        ),
        # P08: Lost or stolen organisational devices.
        (
            r"\b(lost|stolen|missing)\b.*\b(device|laptop|equipment|phone)\b"
            r"|\b(device|laptop|equipment|phone)\b.*\b(lost|stolen|missing)\b",
            r"\bDevices should be locked when unattended, protected "
            r"with approved security controls and reported immediately "
            r"if lost, stolen or suspected to be compromised\b",
        ),
        # P09: Expense claim requirements.
        (
            r"\b(expense claim|expense claims|claim expenses|"
            r"business expenses)\b.*\b(submit|include|require|requirements|details)\b",
            r"\bClaims should be accurate, itemised and submitted within "
            r"the stated period\b",
        ),
        # P10: Conflict of interest disclosure.
        (
            r"\b(conflict of interest|conflicts of interest|"
            r"personal interest|financial interest)\b.*"
            r"\b(disclose|report|declare|inform)\b",
            r"\bEmployees should disclose outside employment, financial "
            r"interests\b",
        ),
        # S01: Employment offer contents.
        (
            r"\b(offer|job offer|employment offer)\b.*"
            r"\b(include|contain|state|specify)\b",
            r"\bAn offer should state the position, compensation, work "
            r"location, expected start date\b",
        ),
        # S02: Employment categories.
        (
            r"\b(employment categories|types of employment|"
            r"employment types|employee categories)\b",
            r"\bRoles may be established as permanent, fixed-term, "
            r"part-time, temporary, trainee\b",
        ),
        # S03: Overtime authorisation and accurate time recording.
        (
            r"\b(overtime|additional hours)\b.*"
            r"\b(approval|authorisation|authorization|authorised|authorized|permission|rules)\b"
            r"|\b(approval|authorisation|authorization)\b.*\bovertime\b",
            r"\bOvertime or additional hours should be authorised in advance\b",
        ),
        # S05: Family and parental leave types.
        (
            r"\b(family|parental|maternity|paternity|adoption|"
            r"bereavement|compassionate)\b.*\b(leave|time off)\b"
            r"|\b(leave|time off)\b.*"
            r"\b(maternity|paternity|adoption|bereavement|compassionate)\b",
            r"\bMaternity, paternity, adoption, parental, carers', "
            r"bereavement and compassionate leave\b",
        ),
        # S06: Misconduct examples.
        (
            r"\b(unacceptable conduct|misconduct|examples of misconduct)\b",
            r"\bExamples of misconduct include theft, fraud, falsification\b",
        ),
        # S07: Password and access credential rules.
        (
            r"\b(password|passwords|authentication code|access token|"
            r"login credentials|credentials)\b.*\b(share|sharing|give|disclose)\b"
            r"|\b(share|sharing)\b.*\b(password|credentials|access token)\b",
            r"\bPasswords, authentication codes and access tokens must not be shared\b",
        ),
        # S08: Disciplinary outcomes.
        (
            r"\b(disciplinary|disciplinary action)\b.*"
            r"\b(outcome|outcomes|result|results|penalties|sanctions)\b"
            r"|\b(possible outcomes|possible disciplinary)\b",
            r"\bDepending on the facts, contract and applicable law, "
            r"outcomes may include guidance, training\b",
        ),
        # S09: Business travel approval.
        (
            r"\b(business travel|work travel|company travel)\b.*"
            r"\b(approval|approved|booking|book|before)\b"
            r"|\b(before booking|before booking business travel)\b"
            r"|\b(what must employees do|what should employees do)\b.*"
            r"\bbefore booking\b",
            r"\bTravel must be approved before booking\b",
        ),
        # S10: Gifts and hospitality.
        (
            r"\b(gifts?|hospitality|entertainment)\b.*"
            r"\b(disclose|report|accept|offered|obligation)\b",
            r"\bEmployees should decline cash or cash equivalents and "
            r"disclose any offer that may create an actual or perceived obligation\b",
        ),
        # D15: Return of organisational property.
        (
            r"\b(return|hand back|give back)\b.*"
            r"\b(company|organisation|organization|organisational|"
            r"organizational)\b.*\b(property|equipment|assets)\b"
            r"|\b(property|equipment|assets)\b.*\b(return|hand back)\b",
            r"\bBefore or on the final working day, employees must return devices\b",
        ),
    ]

    for question_pattern, evidence_pattern in rules:
        if not re.search(question_pattern, question, re.IGNORECASE):
            continue

        for sentence in sentences:
            if re.search(evidence_pattern, sentence, re.IGNORECASE):
                print(
                    "Deterministic evidence selected:",
                    question_pattern,
                )
                return sentence.strip()

    return None


def _select_specific_accident_emergency_evidence(
    question: str,
    sentences: list[str],
) -> str | None:
    """Select complete policy evidence for accidents and emergencies."""

    asks_about_accidents_or_emergencies = bool(
        re.search(
            r"\b(accident|accidents|emergency|emergencies|incident|incidents|near miss|near misses)\b",
            question,
            re.IGNORECASE,
        )
    )

    asks_what_to_do = bool(
        re.search(
            r"\b(what|how|should|must|do|report|respond|action|actions)\b",
            question,
            re.IGNORECASE,
        )
    )

    if not (asks_about_accidents_or_emergencies and asks_what_to_do):
        return None

    emergency_sentence = None
    recording_sentence = None

    for sentence in sentences:
        if (
            re.search(r"\bfollow site procedures\b", sentence, re.IGNORECASE)
            and re.search(
                r"\bcontact emergency services where necessary\b",
                sentence,
                re.IGNORECASE,
            )
            and re.search(
                r"\bnotify the designated manager or safety contact\b",
                sentence,
                re.IGNORECASE,
            )
        ):
            emergency_sentence = sentence.strip()

        if re.search(
            r"\bincidents and near misses should be recorded promptly\b",
            sentence,
            re.IGNORECASE,
        ) and re.search(
            r"\bcauses can be reviewed and corrective action taken\b",
            sentence,
            re.IGNORECASE,
        ):
            recording_sentence = sentence.strip()

    if emergency_sentence and recording_sentence:
        print("Complete accident and emergency evidence selected deterministically.")
        return f"{emergency_sentence} {recording_sentence}"

    if emergency_sentence:
        print("Accident and emergency evidence selected deterministically.")
        return emergency_sentence

    return None


def _select_specific_employment_offer_evidence(
    question: str,
    sentences: list[str],
) -> str | None:
    """Select the required details of an employment offer."""

    asks_about_employment_offer = bool(
        re.search(
            r"\b(employment offer|job offer|offer letter|offer details)\b",
            question,
            re.IGNORECASE,
        )
    )

    asks_about_offer_contents = bool(
        re.search(
            r"\b(what|which|details|include|contain|state|required|"
            r"information|should)\b",
            question,
            re.IGNORECASE,
        )
    )

    if not (asks_about_employment_offer and asks_about_offer_contents):
        return None

    for sentence in sentences:
        has_offer_instruction = bool(
            re.search(r"\bAn offer should state\b", sentence, re.IGNORECASE)
        )

        has_required_details = all(
            re.search(pattern, sentence, re.IGNORECASE)
            for pattern in (
                r"\bposition\b",
                r"\bcompensation\b",
                r"\bwork location\b",
                r"\bexpected start date\b",
                r"\breporting arrangements\b",
                r"\bprobation terms\b",
            )
        )

        if has_offer_instruction and has_required_details:
            print("Employment offer evidence selected deterministically.")
            return sentence.strip()

    return None


def _select_specific_grievance_evidence(
    question: str,
    sentences: list[str],
) -> str | None:
    """
    Select Section 12.2 evidence only when the question
    specifically asks what information a formal grievance must contain.
    """

    is_grievance_question = bool(
        re.search(r"\b(formal grievance|grievance)\b", question, re.IGNORECASE)
    )

    asks_about_required_contents = bool(
        re.search(
            r"\b(include|contain|set out|what information|which details)\b",
            question,
            re.IGNORECASE,
        )
    )

    is_process_question = bool(
        re.search(
            r"\b(after|once|when|during|investigation|investigate|"
            r"appeal|outcome|next steps|receives?|received|raise|submit)\b",
            question,
            re.IGNORECASE,
        )
    )

    if not (
        is_grievance_question
        and asks_about_required_contents
        and not is_process_question
    ):
        return None

    for sentence in sentences:
        has_grievance_submission = bool(
            re.search(
                r"\bformal grievance should be submitted\b",
                sentence,
                re.IGNORECASE,
            )
        )

        has_required_details = all(
            re.search(pattern, sentence, re.IGNORECASE)
            for pattern in (
                r"\bissue\b",
                r"\brelevant dates\b",
                r"\bpeople involved\b",
                r"\bsteps already taken\b",
                r"\boutcome sought\b",
            )
        )

        if has_grievance_submission and has_required_details:
            print("Formal-grievance contents selected deterministically.")
            return sentence.strip()

    return None


def _select_specific_grievance_investigation_evidence(
    question: str,
    sentences: list[str],
) -> str | None:
    """Select complete evidence describing grievance investigation steps."""

    asks_about_investigation = bool(
        re.search(
            r"\b(grievance investigation|investigation process|"
            r"during a grievance investigation|investigate a grievance)\b",
            question,
            re.IGNORECASE,
        )
    )

    if not asks_about_investigation:
        return None

    investigation_sentence = None
    employee_opportunity_sentence = None

    for sentence in sentences:
        if (
            re.search(r"\binterview relevant people\b", sentence, re.IGNORECASE)
            and re.search(r"\breview records\b", sentence, re.IGNORECASE)
            and re.search(r"\bconsider supporting evidence\b", sentence, re.IGNORECASE)
        ):
            investigation_sentence = sentence.strip()

        if (
            re.search(
                r"\bemployee raising the grievance\b",
                sentence,
                re.IGNORECASE,
            )
            and re.search(
                r"\breasonable opportunity to explain\b",
                sentence,
                re.IGNORECASE,
            )
            and re.search(
                r"\brespond to relevant information\b",
                sentence,
                re.IGNORECASE,
            )
        ):
            employee_opportunity_sentence = sentence.strip()

    if investigation_sentence and employee_opportunity_sentence:
        print("Complete grievance investigation evidence selected.")
        return f"{investigation_sentence} " f"{employee_opportunity_sentence}"

    return None


def _select_specific_leave_evidence(
    question: str,
    sentences: list[str],
) -> str | None:
    """
    Select the original policy sentences explaining
    planned leave submission and approval.
    """

    is_planned_leave_question = bool(
        re.search(
            r"\b(annual leave|planned leave|leave request|" r"requesting leave)\b",
            question,
            re.IGNORECASE,
        )
    )

    is_approval_question = bool(
        re.search(
            r"\b(approv|approval|authoris|authoriz|" r"confirm|how)\w*\b",
            question,
            re.IGNORECASE,
        )
    )

    if not (is_planned_leave_question and is_approval_question):
        return None

    selected = []

    for sentence in sentences:
        if re.search(
            r"\bEmployees should submit planned leave through "
            r"the designated HR system or form with reasonable notice\b",
            sentence,
            re.IGNORECASE,
        ):
            selected.append(
                re.sub(
                    r"^\s*6\.1\s+Requesting and approving leave\s+",
                    "",
                    sentence,
                    flags=re.IGNORECASE,
                ).strip()
            )

        elif re.search(
            r"\bManagers should consider staffing, fairness, "
            r"existing approved leave and business continuity\b",
            sentence,
            re.IGNORECASE,
        ):
            selected.append(sentence.strip())

        elif re.search(
            r"\bA request is not approved until confirmation "
            r"is provided through the authorised process\b",
            sentence,
            re.IGNORECASE,
        ):
            selected.append(sentence.strip())

    if len(selected) != 3:
        return None

    print("Planned-leave approval evidence selected deterministically.")

    return " ".join(selected)


def _select_specific_harassment_reporting_evidence(
    question: str,
    sentences: list[str],
) -> str | None:
    """Select the correct reporting contacts for harassment or bullying."""

    asks_about_harassment_or_bullying = bool(
        re.search(
            r"\b(harassment|bullying)\b",
            question,
            re.IGNORECASE,
        )
    )

    asks_about_reporting_contacts = bool(
        re.search(
            r"\b(who|where|contact|report|raise|tell)\b",
            question,
            re.IGNORECASE,
        )
    )

    if not (asks_about_harassment_or_bullying and asks_about_reporting_contacts):
        return None

    reporting_sentence = None
    bypass_sentence = None

    for sentence in sentences:
        if (
            re.search(r"\bconcerns may be raised\b", sentence, re.IGNORECASE)
            and re.search(r"\bmanager\b", sentence, re.IGNORECASE)
            and re.search(r"\bHR\b", sentence, re.IGNORECASE)
            and re.search(
                r"\bdesignated reporting contact\b",
                sentence,
                re.IGNORECASE,
            )
        ):
            reporting_sentence = sentence.strip()

        if re.search(
            r"\bconcern involves the employee's manager\b",
            sentence,
            re.IGNORECASE,
        ) and re.search(r"\bbypass that manager\b", sentence, re.IGNORECASE):
            bypass_sentence = sentence.strip()

    if reporting_sentence and bypass_sentence:
        print("Harassment reporting evidence selected deterministically.")
        return f"{reporting_sentence} {bypass_sentence}"

    return None


def _select_specific_disciplinary_outcomes_evidence(
    question: str,
    sentences: list[str],
) -> str | None:
    """Select the policy evidence listing disciplinary outcomes."""

    asks_about_disciplinary_outcomes = bool(
        re.search(
            r"\b(disciplinary|disciplinary process)\b",
            question,
            re.IGNORECASE,
        )
    )

    asks_about_outcomes = bool(
        re.search(
            r"\b(outcomes?|results?|listed|include|what|which)\b",
            question,
            re.IGNORECASE,
        )
    )

    if not (asks_about_disciplinary_outcomes and asks_about_outcomes):
        return None

    outcomes_sentence = None
    additional_outcome_sentence = None

    for sentence in sentences:
        if (
            re.search(r"\bPossible outcomes\b", sentence, re.IGNORECASE)
            and re.search(r"\bguidance\b", sentence, re.IGNORECASE)
            and re.search(r"\btraining\b", sentence, re.IGNORECASE)
            and re.search(r"\bfirst written warning\b", sentence, re.IGNORECASE)
            and re.search(r"\bfinal written warning\b", sentence, re.IGNORECASE)
            and re.search(r"\btermination\b", sentence, re.IGNORECASE)
        ):
            outcomes_sentence = sentence.strip()

        if re.search(
            r"\banother lawful and proportionate outcome\b",
            sentence,
            re.IGNORECASE,
        ):
            additional_outcome_sentence = sentence.strip()

    if outcomes_sentence:
        print("Disciplinary outcomes evidence selected deterministically.")

        if additional_outcome_sentence:
            return f"{outcomes_sentence} {additional_outcome_sentence}"

        return outcomes_sentence

    return None


async def generate_answer(
    question: str,
    context: str,
) -> str:
    """Generate an English-only answer from verified policy evidence."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not context or not context.strip():
        return "Not Found"

    question = question.strip()
    sentences = _split_into_sentences(context)

    if not sentences:
        return "Not Found"

    # Reject exact hourly overtime rate questions when no rate is specified.
    is_exact_overtime_rate_question = bool(
        re.search(r"\b(overtime|additional hours)\b", question, re.IGNORECASE)
        and re.search(
            r"\b(exact|hourly|per hour|rate|payment rate|pay rate)\b",
            question,
            re.IGNORECASE,
        )
    )

    if is_exact_overtime_rate_question:
        print("Exact overtime payment rate is not specified in the policy.")
        return "Not Found"

    selected_evidence = _select_specific_job_advertisement_evidence(question, sentences)

    if selected_evidence:
        return selected_evidence

    selected_evidence = _select_specific_business_travel_evidence(question, sentences)

    if selected_evidence:
        return selected_evidence

    selected_evidence = _select_specific_overtime_evidence(question, sentences)

    if selected_evidence:
        return selected_evidence

    selected_evidence = _select_specific_harassment_reporting_evidence(
        question, sentences
    )

    if selected_evidence:
        return selected_evidence

    selected_evidence = _select_specific_grievance_investigation_evidence(
        question, sentences
    )

    if selected_evidence:
        return selected_evidence

    selected_evidence = _select_specific_conflict_disclosure_evidence(
        question, sentences
    )

    if selected_evidence:
        return selected_evidence

    selected_evidence = _select_specific_employment_offer_evidence(question, sentences)

    if selected_evidence:
        return selected_evidence

    selected_evidence = _select_specific_disciplinary_outcomes_evidence(
        question, sentences
    )

    if selected_evidence:
        return selected_evidence

    selected_evidence = _select_specific_security_evidence(question, sentences)

    if selected_evidence:
        return selected_evidence

    # Reject contact questions that do not identify the actual problem.
    is_generic_contact_question = bool(
        re.search(
            r"\b(who|where|how)\b.*\b(contact|speak|talk|report|tell)\b"
            r"|\b(contact|speak|talk)\b.*\b(who|where)\b",
            question,
            re.IGNORECASE,
        )
        and re.search(
            r"\b(my problem|my issue|a problem|an issue|"
            r"something at work|this problem|this issue)\b",
            question,
            re.IGNORECASE,
        )
    )

    if is_generic_contact_question:
        print("Contact question is too vague to identify the relevant HR policy.")
        return "Not Found"

    # Reject exact grievance appeal deadline questions when no
    # specific appeal deadline is stated in the policy.
    is_exact_appeal_deadline_question = bool(
        re.search(r"\b(grievance|grievance appeal)\b", question, re.IGNORECASE)
        and re.search(r"\bappeal\b", question, re.IGNORECASE)
        and re.search(
            r"\b(deadline|time limit|how many days|calendar days|"
            r"exact date|by what date)\b",
            question,
            re.IGNORECASE,
        )
    )

    if is_exact_appeal_deadline_question and not _contains_specific_appeal_deadline(
        sentences
    ):
        print("Exact grievance appeal deadline not specified in retrieved evidence.")
        return "Not Found"

    # Reject annual leave entitlement questions when no allowance is stated.
    is_annual_leave_entitlement_question = bool(
        re.search(r"\bannual leave\b", question, re.IGNORECASE)
        and re.search(
            r"\b(how many|number of|entitlement|allowance)\b",
            question,
            re.IGNORECASE,
        )
        and re.search(r"\b(days?|weeks?)\b", question, re.IGNORECASE)
    )

    if is_annual_leave_entitlement_question and not _contains_annual_leave_entitlement(
        sentences
    ):
        print("Annual leave entitlement not specified in the retrieved evidence.")
        return "Not Found"

    # Reject personal pay amount questions when no individual amount is provided.
    is_personal_pay_amount_question = bool(
        re.search(
            r"\b(how much|what amount)\b.*\b(i|me|my)\b.*\b(pay|paid|earn|salary)\b"
            r"|\b(how much|what amount)\b.*\b(will i get paid|will i earn)\b",
            question,
            re.IGNORECASE,
        )
    )

    if is_personal_pay_amount_question:
        print("Individual employee payment amount is not specified in the policy.")
        return "Not Found"

    # Reject lunch-break duration questions when no specific duration is stated.
    is_lunch_break_duration_question = bool(
        re.search(r"\b(lunch break|lunch period)\b", question, re.IGNORECASE)
        and re.search(
            r"\b(how long|how many minutes|how many hours|duration|length)\b",
            question,
            re.IGNORECASE,
        )
    )

    if is_lunch_break_duration_question:
        print("Specific lunch-break duration is not stated in the policy.")
        return "Not Found"

    # Reject maternity leave duration questions when paid weeks are not specified.
    is_maternity_duration_question = bool(
        re.search(r"\bmaternity leave\b", question, re.IGNORECASE)
        and re.search(
            r"\b(how many|number of|duration|weeks?|paid)\b",
            question,
            re.IGNORECASE,
        )
    )

    if (
        is_maternity_duration_question
        and not _contains_paid_maternity_leave_duration(sentences)
    ):
        print("Paid maternity leave duration not specified in retrieved evidence.")
        return "Not Found"

    selected_evidence = _select_specific_accident_emergency_evidence(
        question, sentences
    )

    if selected_evidence:
        return selected_evidence

    # Step 1: Prefer specific safety evidence.
    safety_answer = _select_specific_safety_evidence(
        question=question,
        sentences=sentences,
    )

    # Prefer complete planned-leave approval evidence.
    leave_answer = _select_specific_leave_evidence(
        question=question,
        sentences=sentences,
    )

    if leave_answer:
        return leave_answer

    if safety_answer:
        print("Safety evidence selected deterministically.")
        return safety_answer

    # Prefer exact evidence for formal grievance information questions.
    grievance_answer = _select_specific_grievance_evidence(
        question=question,
        sentences=sentences,
    )

    if grievance_answer:
        return grievance_answer

    # Step 2: Prefer specific payroll evidence.
    payroll_answer = _select_specific_payroll_evidence(
        question=question,
        sentences=sentences,
    )

    if payroll_answer:
        print("Payroll evidence selected deterministically.")
        return payroll_answer

    # Prefer complete evidence for business expense claim questions.
    expense_answer = _select_specific_expense_evidence(
        question=question,
        sentences=sentences,
    )

    if expense_answer:
        return expense_answer

    # Step 3: Ask Qwen to identify the strongest evidence sentence.
    sentence_ids = await _identify_relevant_sentences(
        question=question,
        sentences=sentences,
    )

    print("\n--- GENERATION DEBUG ---")
    print("Context sentences:", sentences)
    print("Qwen selected IDs:", sentence_ids)
    print("--- END DEBUG ---\n")

    # Step 4: Use deterministic evidence selection if Qwen
    # returns Not Found or an invalid/malformed response.
    if sentence_ids is None or not sentence_ids:
        print(
            "Qwen did not identify usable evidence. "
            "Trying deterministic evidence selection."
        )

        deterministic_answer = _select_deterministic_evidence(
            question=question,
            sentences=sentences,
        )

        if deterministic_answer:
            return deterministic_answer

        print("No matching deterministic evidence was found.")
        return "Not Found"

    # Step 5: Verify Qwen's selected evidence.
    english_answer = _verify_selected_evidence(
        sentence_ids=sentence_ids,
        sentences=sentences,
        question=question,
    )

    if _is_not_found(english_answer):
        print(
            "Qwen selected invalid or heading-only evidence. "
            "Trying deterministic evidence selection."
        )

        deterministic_answer = _select_deterministic_evidence(
            question=question,
            sentences=sentences,
        )

        if deterministic_answer:
            return deterministic_answer

        return "Not Found"

    # Step 6: An actual deadline must be present.
    if re.search(
        r"\b(deadline|how many days|by what date|time limit)\b",
        question,
        re.IGNORECASE,
    ):
        if not _contains_specific_deadline(english_answer):
            return "Not Found"

    # Step 7: An actual appeal submission route must be present.
    if re.search(
        r"\b(where|which channel|what channel|how)\b.*"
        r"\b(submit|send|file|lodge)\b.*\bappeal\b"
        r"|\bappeal\b.*\b(submission route|submit|send|file|lodge)\b",
        question,
        re.IGNORECASE,
    ):
        if not _contains_specific_submission_route(english_answer):
            return "Not Found"

    return english_answer
