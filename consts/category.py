from reportlab.lib.colors import Color

CATEGORY_INFO = {
    "LATENCY_WAIVER": {
        "display_name": "Latency_Waiver",
        "emoji": "⏳",  # Hourglass to denote delay/latency
        "order": 12,
        "color": Color(255/255, 255/255, 204/255, alpha=0.4)  # Pale yellow
    },
    "FORCE_MAJEURE_WAIVER": {
        "display_name": "Force_Majeure_Waiver",
        "emoji": "🌪️",  # No + natural disaster
        "order": 13,
        "color": Color(255/255, 230/255, 204/255, alpha=0.4)  # Pale orange
    },
    "OFFNET_DEPLOYMENT_SLA_PENALTIES": {
        "display_name": "Off-Net_SLA_Penalties",
        "emoji": "📡❌",  # Network antenna with cross
        "order": 14,
        "color": Color(204/255, 255/255, 204/255, alpha=0.4)  # Pale green
    },
    "ONNET_DEPLOYMENT_SLA_PENALTIES": {
        "display_name": "On-Net_SLA_Penalties",
        "emoji": "🟢📡",  # Green indicator + network
        "order": 15,
        "color": Color(204/255, 255/255, 255/255, alpha=0.4)  # Pale cyan
    },
    "DEPLOYMENT_SLA_PENALTIES": {
        "display_name": "Deployment_SLA_Penalties",
        "emoji": "🚧📆",  # Construction + deadline
        "order": 16,
        "color": Color(204/255, 204/255, 255/255, alpha=0.4)  # Pale blue
    },
    "PERFORMANCE_PENALTIES": {
        "display_name": "Performance_Penalties",
        "emoji": "📉⚠️",  # Downward trend + caution
        "order": 17,
        "color": Color(255/255, 204/255, 255/255, alpha=0.4)  # Pale magenta
    }
}

CATEGORY_KEYWORDS = {
    "LATENCY_WAIVER": {
        "primary_keywords": [
            "latency waiver", "latency exemption", "delay exemption", "response time waiver",
            "latency threshold waiver", "delay tolerance", "latency exception", "response time exception",
            "latency relief", "delay relief", "performance delay waiver", "timing waiver"
        ],
        "and_keywords": ["hours", "milliseconds", "response", "performance", "threshold"]
    },
    "FORCE_MAJEURE_WAIVER": {
        "primary_keywords": [
            "force majeure waiver",
            "force majeure exemption",
            "force majeure exception",
            "act of god waiver",
            "natural disaster waiver",
            "force majeure relief",
            "force majeure override",
            "force majeure exclusion",
            "unforeseen circumstances waiver",
            "force majeure"
        ],
        "and_keywords": ["hours", "liability", "obligations", "performance", "excused", "days", "terminate"]
    },
    "OFFNET_DEPLOYMENT_SLA_PENALTIES": {
        "primary_keywords": [
            # Strong compound keywords (these should trigger 90% confidence)
            "off-net sla penalty",
            "off-net penalty", 
            "off-net deployment penalty",
            "off-net service penalty",
            "off-net violation penalty",
            "off-net breach penalty",
            "off net sla penalty",
            "off net penalty",
            "off network penalty",
            "penalties for off-net delivery",
            "off-net service breach",
            "failure of third party network",
            "delay in off-net provisioning",
            "off-net circuit penalty",
            "credit for off-net delay",
            "off-net service level violation",
            "off-net installation delay penalty",
            "third-party SLA penalty"
        ],
        "and_keywords": ["deployment", "installation", "provisioning", "delay", "timeline"]
    },
    "ONNET_DEPLOYMENT_SLA_PENALTIES": {
        "primary_keywords": [
            # Strong compound keywords (these should trigger 90% confidence)
            "on-net sla penalty",
            "on-net penalty",
            "on-net deployment penalty",
            "on-net service penalty", 
            "on-net violation penalty",
            "on-net breach penalty",
            "on net sla penalty",
            "on net penalty",
            "on network penalty",
            "penalties for on-net delivery",
            "on-net service breach",
            "failure within provider network",
            "on-net provisioning delay",
            "on-net circuit penalty",
            "credit for on-net delay",
            "on-net service level violation",
            "on-net installation delay penalty",
            "on-net SLA compensation"
        ],
        "and_keywords": ["deployment", "installation", "provisioning", "delay", "timeline"]
    },
    "DEPLOYMENT_SLA_PENALTIES": {
        "primary_keywords": [
            "deployment sla penalty",  
            "rollout penalty",
            "days past deployment",
            "setup penalty",
            "provisioning penalty",
            "deployment delay",
            "service deployment penalty",
            "implementation penalty",
            "service delay credit",
            "delay credit",
            "fail to deploy",
            "delay in deployment",
            "deployment Date Missed",
            "Delivery Delay Service Level Agreement",
            "if not ready on"

        ],
        "and_keywords": [
            "delay",
            "deadline",
            "credit",
            "days past",
            "mrc",
            "day",
            "month",
            "due",
            "not ready",
            "hours"
        ]
  },
  "PERFORMANCE_PENALTIES": {
        "primary_keywords": [
            "performance credit",
            "performance management requirement",
            "service outage",
            "outage credit",
            "availability service level agreement"
        ],
        "and_keywords": [
            "credit",
            "mrc",
            "availability",
            "delay",
            "day",
            "month",
            "hours"
        ]
  }
}