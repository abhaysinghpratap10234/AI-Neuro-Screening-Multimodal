"""
pipelines/risk_predictor.py
---------------------------
User-friendly Autism Risk Level Screening logic for the 23-Question M-CHAT Checklist
(English + Hindi), Child Background Details (Name, Age in Months, Gender, Family ASD,
Jaundice, Chickenpox), Age Guidance Notice, and Domain-Based Next-Steps Guidance.
"""

from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

# Exact 23 M-CHAT Questions (English + Natural Hindi Translations)
MCHAT_QUESTIONS = [
    {"id": 1, "text": "Does your child enjoy being swung, bounced on your knee, etc.?", "text_hi": "क्या आपके बच्चे को झूला झूलना या आपके घुटने पर उछलना पसंद है?", "risk_answer": "No", "critical": False, "category": "Sensory & Motor", "category_hi": "संवेदी और मोटर"},
    {"id": 2, "text": "Does your child take an interest in other children?", "text_hi": "क्या आपका बच्चा दूसरे बच्चों में रुचि लेता है?", "risk_answer": "No", "critical": True, "category": "Social Interest", "category_hi": "सामाजिक रुचि"},
    {"id": 3, "text": "Does your child like climbing on things, such as up stairs?", "text_hi": "क्या आपके बच्चे को सीढ़ियों या ऊँची चीज़ों पर चढ़ना पसंद है?", "risk_answer": "No", "critical": False, "category": "Sensory & Motor", "category_hi": "संवेदी और मोटर"},
    {"id": 4, "text": "Does your child enjoy playing peek-a-boo/hide-and-seek?", "text_hi": "क्या आपका बच्चा छुपन-छुपाई (पीक-अ-बू) खेलना पसंद करता है?", "risk_answer": "No", "critical": False, "category": "Social Play", "category_hi": "सामाजिक खेल"},
    {"id": 5, "text": "Does your child ever pretend, for example, to talk on the phone or take care of dolls, or pretend other things?", "text_hi": "क्या आपका बच्चा कभी नाटक (प्रिटेंड प्ले) करता है, जैसे फोन पर बात करना या गुड़िया की देखभाल करना?", "risk_answer": "No", "critical": False, "category": "Imaginative Play", "category_hi": "कल्पनाशील खेल"},
    {"id": 6, "text": "Does your child ever use his/her index finger to point, to ask for something?", "text_hi": "क्या आपका बच्चा कुछ माँगने के लिए कभी अपनी तर्जनी (इंडेक्स फिंगर) से इशारा करता है?", "risk_answer": "No", "critical": False, "category": "Communication", "category_hi": "संचार"},
    {"id": 7, "text": "Does your child ever use his/her index finger to point, to indicate interest in something?", "text_hi": "क्या आपका बच्चा किसी चीज़ में रुचि दिखाने के लिए उँगली से इशारा करता है?", "risk_answer": "No", "critical": True, "category": "Joint Attention", "category_hi": "संयुक्त ध्यान"},
    {"id": 8, "text": "Can your child play properly with small toys (e.g. cars or bricks) without just mouthing, fiddling, or dropping them?", "text_hi": "क्या आपका बच्चा छोटे खिलौनों (जैसे कार या ब्लॉक) को मुँह में डालने या फेंकने के बजाय ठीक से खेलता है?", "risk_answer": "No", "critical": False, "category": "Functional Play", "category_hi": "सही खेल"},
    {"id": 9, "text": "Does your child ever bring objects over to you (parent) to show you something?", "text_hi": "क्या आपका बच्चा कभी आपको कोई चीज़ दिखाने के लिए आपके पास लाता है?", "risk_answer": "No", "critical": True, "category": "Joint Attention", "category_hi": "संयुक्त ध्यान"},
    {"id": 10, "text": "Does your child look you in the eye for more than a second or two?", "text_hi": "क्या आपका बच्चा एक-दो सेकंड से ज़्यादा समय तक आपकी आँखों में देखता है?", "risk_answer": "No", "critical": False, "category": "Eye Contact", "category_hi": "आँखों का संपर्क"},
    {"id": 11, "text": "Does your child ever seem oversensitive to noise? (e.g., plugging ears)", "text_hi": "क्या आपका बच्चा कभी शोर के प्रति अत्यधिक संवेदनशील लगता है (जैसे कान बंद करना)?", "risk_answer": "Yes", "critical": False, "category": "Sensory Sensitivity", "category_hi": "ध्वनि संवेदनशीलता"},
    {"id": 12, "text": "Does your child smile in response to your face or your smile?", "text_hi": "क्या आपका बच्चा आपके चेहरे या मुस्कान को देखकर वापस मुस्कुराता है?", "risk_answer": "No", "critical": False, "category": "Social Reciprocity", "category_hi": "सामाजिक प्रतिक्रिया"},
    {"id": 13, "text": "Does your child imitate you? (e.g., you make a face—will your child imitate it?)", "text_hi": "क्या आपका बच्चा आपकी नकल करता है (जैसे आप कोई चेहरा बनाएँ तो वह भी वैसा करे)?", "risk_answer": "No", "critical": True, "category": "Imitation", "category_hi": "नकल करना"},
    {"id": 14, "text": "Does your child respond to his/her name when you call?", "text_hi": "जब आप बच्चे का नाम पुकारते हैं, तो क्या वह प्रतिक्रिया देता है?", "risk_answer": "No", "critical": True, "category": "Social Response", "category_hi": "नाम पर प्रतिक्रिया"},
    {"id": 15, "text": "If you point at a toy across the room, does your child look at it?", "text_hi": "यदि आप कमरे के दूसरी तरफ किसी खिलौने की ओर इशारा करें, तो क्या बच्चा उधर देखता है?", "risk_answer": "No", "critical": True, "category": "Joint Attention", "category_hi": "संयुक्त ध्यान"},
    {"id": 16, "text": "Does your child walk?", "text_hi": "क्या आपका बच्चा चलता है?", "risk_answer": "No", "critical": False, "category": "Motor Development", "category_hi": "शारीरिक विकास"},
    {"id": 17, "text": "Does your child look at things you are looking at?", "text_hi": "क्या आपका बच्चा उन चीज़ों की ओर देखता है जिन्हें आप देख रहे होते हैं?", "risk_answer": "No", "critical": False, "category": "Joint Attention", "category_hi": "संयुक्त ध्यान"},
    {"id": 18, "text": "Does your child make unusual finger movements near his/her face?", "text_hi": "क्या आपका बच्चा अपने चेहरे के पास उँगलियों की असामान्य हरकतें करता है?", "risk_answer": "Yes", "critical": False, "category": "Repetitive Behavior", "category_hi": "दोहराव वाला व्यवहार"},
    {"id": 19, "text": "Does your child try to attract your attention to his/her own activity?", "text_hi": "क्या आपका बच्चा अपनी गतिविधि की ओर आपका ध्यान आकर्षित करने की कोशिश करता है?", "risk_answer": "No", "critical": False, "category": "Social Sharing", "category_hi": "सामाजिक जुड़ाव"},
    {"id": 20, "text": "Have you ever wondered if your child is deaf?", "text_hi": "क्या आपको कभी ऐसा लगा है कि आपका बच्चा सुन नहीं पाता (बहरा है)?", "risk_answer": "Yes", "critical": False, "category": "Auditory Attention", "category_hi": "श्रवण ध्यान"},
    {"id": 21, "text": "Does your child understand what people say?", "text_hi": "क्या आपका बच्चा समझता है कि लोग क्या कह रहे हैं?", "risk_answer": "No", "critical": False, "category": "Communication", "category_hi": "संचार"},
    {"id": 22, "text": "Does your child sometimes stare at nothing or wander with no purpose?", "text_hi": "क्या आपका बच्चा कभी बिना किसी कारण के शून्य में घूरता है या बिना उद्देश्य घूमता रहता है?", "risk_answer": "Yes", "critical": False, "category": "Attention & Focus", "category_hi": "ध्यान और एकाग्रता"},
    {"id": 23, "text": "Does your child look at your face to check your reaction when faced with something unfamiliar?", "text_hi": "किसी अनजान चीज़ को देखकर क्या बच्चा आपकी प्रतिक्रिया जानने के लिए आपके चेहरे की ओर देखता है?", "risk_answer": "No", "critical": False, "category": "Social Referencing", "category_hi": "सामाजिक संदर्भ"},
]

# Domain-based parent-friendly next steps & early activity guidance
DOMAIN_GUIDANCE = {
    "Joint Attention": "Practice pointing to colorful toys or picture-book objects and saying 'Look!' together; celebrate with praise when your child follows your gaze or finger.",
    "Social Interest": "Encourage short, structured playdates with one calm peer and simple turn-taking games like rolling a ball back and forth.",
    "Eye Contact": "Sit at your child's eye level during play, songs, or feeding, holding favorite toys near your eyes before handing them over.",
    "Social Response": "Call your child's name from close range with a warm smile, and consider checking hearing with a pediatrician if response to name is consistently absent.",
    "Auditory Attention": "Schedule a routine pediatric hearing check to rule out ear fluid or hearing issues if your child rarely turns toward sounds or voices.",
    "Communication": "Use simple 1–2 word phrases paired with gestures, and pause for a few seconds to give your child time to point or vocalize before handing requested items.",
    "Imitation": "Play mirror games with clapping, waving bye-bye, or funny faces, gently praising any attempt to copy your movement or sound.",
    "Social Play": "Engage in face-to-face routines like peek-a-boo, tickle pauses, and simple chase games that invite eye contact and anticipation.",
    "Imaginative Play": "Model simple pretend actions—such as feeding a teddy bear or stirring a toy cup—and invite your child to join for one step.",
    "Functional Play": "Demonstrate pushing toy cars or stacking 2–3 blocks together rather than letting toys be mouthed or spun repetitively.",
    "Sensory Sensitivity": "Notice triggers like loud appliances or crowded rooms; offer a quiet space, soft ear protection, and gradual gentle exposure.",
    "Repetitive Behavior": "Gently redirect repetitive hand/finger movements toward engaging tactile play (playdough, finger painting, stacking rings).",
    "Sensory & Motor": "Include safe gross-motor play like gentle swinging, climbing cushions, or walking games, and mention any delays to your pediatrician.",
    "Motor Development": "If walking or motor milestones seem delayed for age, consult a pediatrician or pediatric physiotherapist for a developmental check.",
    "Social Reciprocity": "Use animated facial expressions during singing and peek-a-boo to encourage shared smiling and emotional connection.",
    "Social Sharing": "Respond enthusiastically whenever your child holds up a toy or looks back at you during an activity.",
    "Social Referencing": "When encountering a new toy or sound, label your calm emotion ('It's okay, look!') so your child learns to check in with you.",
    "Attention & Focus": "Keep play sessions short (5–10 minutes) in a distraction-free corner with one engaging toy at a time.",
}


def get_age_guidance_notice(age_months):
    """Return an age-appropriateness notice for M-CHAT based on child age in months."""
    if age_months is None:
        return None
    if age_months < 16:
        return (
            f"Age Guidance ({age_months} months): Standard M-CHAT is clinically validated for toddlers aged 16–30 months. "
            "For children under 16 months, use this purely for early milestone tracking and repeat the screening after 16 months."
        )
    if age_months <= 30:
        return (
            f"Age Guidance ({age_months} months): Child is within the standard M-CHAT validated age window (16–30 months)."
        )
    return (
        f"Age Guidance ({age_months} months): Standard M-CHAT is validated for toddlers aged 16–30 months. "
        "For children older than 30 months, some early toddler items (like basic walking) may be less sensitive—please share results with a pediatrician alongside age-appropriate assessments."
    )


def evaluate_mchat_risk(answers_dict, profile_dict=None):
    """
    Evaluate 23 Yes/No answers ('Yes'/'No') + background profile using:
    1. Official M-CHAT screening risk logic (total flagged + critical items)
    2. Percentage-based Screening Risk Index (0% - 100%)
    3. Experimental Mendeley M-CHAT ML Random Forest probability (n=28)
    4. Domain-based next steps & age guidance notice
    """
    profile_dict = profile_dict or {}
    child_name = str(profile_dict.get("name", "Participant")).strip() or "Participant"
    age_months = profile_dict.get("age_months")
    gender = str(profile_dict.get("gender", "Not specified")).strip()
    family_asd = str(profile_dict.get("family_asd", "No")).strip()
    jaundice = str(profile_dict.get("jaundice", "No")).strip()
    chickenpox = str(profile_dict.get("chickenpox", "No")).strip()

    flagged_items = []
    critical_flagged = []
    flagged_domains = []
    ml_row = {}

    for q in MCHAT_QUESTIONS:
        qid = q["id"]
        ans = answers_dict.get(f"Q{qid}", "")
        ml_row[f"Q{qid}"] = 1 if ans == "Yes" else 0
        if ans == q["risk_answer"]:
            flagged_items.append({
                "id": qid,
                "text": q["text"],
                "answer": ans,
                "expected_typical": "No" if q["risk_answer"] == "Yes" else "Yes",
                "critical": q["critical"],
                "category": q["category"],
            })
            if q["category"] not in flagged_domains:
                flagged_domains.append(q["category"])
            if q["critical"]:
                critical_flagged.append(qid)

    total_flags = len(flagged_items)
    crit_count = len(critical_flagged)

    if total_flags >= 3 or crit_count >= 2:
        risk_level = "Elevated Screening Flag — Follow-up Recommended"
        risk_tier = "high"
        mchat_base_pct = 55.0 + ((max(total_flags, 2) - 2) / 21.0) * 25.0 + (crit_count / 6.0) * 10.0
        summary_msg = (
            f"For {child_name}, {total_flags} of 23 M-CHAT items were flagged (including {crit_count} critical items). "
            "On the M-CHAT checklist, 3+ total flags or 2+ critical items indicates an elevated screening flag—scheduling a friendly developmental follow-up with a pediatrician is recommended."
        )
    elif total_flags >= 1:
        risk_level = "Moderate Screening Flag — Monitor Milestones"
        risk_tier = "moderate"
        mchat_base_pct = 20.0 + (total_flags - 1) * 15.0 + crit_count * 10.0
        summary_msg = (
            f"For {child_name}, {total_flags} of 23 M-CHAT items were flagged ({crit_count} critical). "
            "This is below the M-CHAT elevated threshold, so continuing to monitor milestones and mentioning any questions to a pediatrician is helpful."
        )
    else:
        risk_level = "Low Screening Flag — Typical Baseline"
        risk_tier = "low"
        mchat_base_pct = 0.0
        summary_msg = (
            f"For {child_name}, 0 of 23 M-CHAT items were flagged. Responses align with typical developmental baselines on the M-CHAT checklist."
        )

    bg_pct = 0.0
    if family_asd == "Yes":
        bg_pct += 6.0
    if jaundice == "Yes":
        bg_pct += 4.0

    risk_percentage = round(min(100.0, mchat_base_pct + bg_pct), 1)

    domain_guidance = [
        {"domain": dom, "tip": DOMAIN_GUIDANCE[dom]}
        for dom in flagged_domains
        if dom in DOMAIN_GUIDANCE
    ]

    ml_prob = None
    ml_pred_label = None
    mchat_model_path = MODELS_DIR / "mendeley_mchat_only.joblib"
    if mchat_model_path.exists():
        model = joblib.load(mchat_model_path)
        X_df = pd.DataFrame([ml_row], columns=[f"Q{i}" for i in range(1, 24)])
        ml_pred = int(model.predict(X_df)[0])
        ml_prob = float(model.predict_proba(X_df)[0][1])
        ml_pred_label = "ASD Pattern" if ml_pred == 1 else "Control Pattern"

    return {
        "name": child_name,
        "age_months": age_months,
        "age_notice": get_age_guidance_notice(age_months),
        "gender": gender,
        "family_asd": family_asd,
        "jaundice": jaundice,
        "chickenpox": chickenpox,
        "risk_level": risk_level,
        "risk_tier": risk_tier,
        "risk_percentage": risk_percentage,
        "mchat_flag_pct": round((total_flags / 23.0) * 100.0, 1),
        "total_flags": total_flags,
        "critical_flags": crit_count,
        "critical_ids": critical_flagged,
        "flagged_items": flagged_items,
        "domain_guidance": domain_guidance,
        "summary": summary_msg,
        "ml_prob_asd": ml_prob,
        "ml_pred_label": ml_pred_label,
    }
