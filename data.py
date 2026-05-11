"""
data.py — Central Data Store for Resume Matching Engine
========================================================
Contains all raw datasets used in the matching pipeline:
  • 10 candidate resumes with name and comma-separated skills
  • 3 job descriptions from Korean tech companies
  • SKILL_ALIASES dictionary for canonical skill mapping
"""

from typing import Dict, List

# ================================
# RESUME DATASET (10 Candidates)
# ================================

RESUMES: List[Dict[str, str]] = [
    {
        "id": "01",
        "name": "Arjun Sharma",
        "skills": "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning",
        "background": "TCS Intern · BITS Pilani CSE 2024"
    },
    {
        "id": "02",
        "name": "Priya Nair",
        "skills": "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS",
        "background": "Freelance Web Developer · VIT IT 2024"
    },
    {
        "id": "03",
        "name": "Rahul Gupta",
        "skills": "Java, Spring Boot, MySql, Microservices, Docker, kubernates",
        "background": "Infosys SDE Intern · IIT Delhi 2023"
    },
    {
        "id": "04",
        "name": "Sneha Patel",
        "skills": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib",
        "background": "IISc Research Assistant · IIIT Hyderabad AI 2024"
    },
    {
        "id": "05",
        "name": "Vikram Singh",
        "skills": "C++, Algoritms, Data Structure, competitive programming, python",
        "background": "Google SWE Intern · IIT Bombay 2024"
    },
    {
        "id": "06",
        "name": "Ananya Krishnan",
        "skills": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD",
        "background": "Full Stack Developer · NIT Trichy 2022"
    },
    {
        "id": "07",
        "name": "Karan Mehta",
        "skills": "Python, Sklearn, XGboost, feature engineering, SQL, tableau",
        "background": "Data Analyst · Delhi University 2023"
    },
    {
        "id": "08",
        "name": "Deepika Rao",
        "skills": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma",
        "background": "Samsung Android Intern · NSIT 2024"
    },
    {
        "id": "09",
        "name": "Aditya Kumar",
        "skills": "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest",
        "background": "Frontend SDE · Flipkart / IIIT Bangalore"
    },
    {
        "id": "10",
        "name": "Meera Iyer",
        "skills": "python, R, statistics, ML, regression, clustering, Power-BI",
        "background": "Data Science Intern · Wipro 2024"
    }
]


# ================================
# JOB DESCRIPTION DATASET
# ================================

JOB_DESCRIPTIONS: List[Dict[str, str]] = [
    {
        "id": "JD-1",
        "company": "Kakao",
        "location": "Seoul",
        "role": "ML Engineer",
        "required_skills": "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization",
        "preferred_skills": "NLP, BERT, Feature Engineering, Statistics"
    },
    {
        "id": "JD-2",
        "company": "Naver",
        "location": "Seongnam",
        "role": "Backend Engineer",
        "required_skills": "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes",
        "preferred_skills": "REST API, CI/CD, Redis"
    },
    {
        "id": "JD-3",
        "company": "Line",
        "location": "Seoul",
        "role": "Frontend Engineer",
        "required_skills": "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS",
        "preferred_skills": "Node.js, GraphQL, Redux, Jest, AWS"
    }
]


# ================================
# SKILL ALIASES
# ================================

SKILL_ALIASES: Dict[str, str] = {

    # Languages
    "python": "python",
    "pyhton": "python",

    "java": "java",

    "javascript": "javascript",
    "javascrpit": "javascript",
    "js": "javascript",

    "typescript": "typescript",
    "typescrpit": "typescript",

    "c++": "cpp",
    "cpp": "cpp",

    "r": "r",

    "kotlin": "kotlin",

    # ML / Data
    "machinelearning": "machine_learning",
    "machine learning": "machine_learning",
    "ml": "machine_learning",
    "sklearn": "machine_learning",

    "deeplearning": "deep_learning",
    "deep learning": "deep_learning",
    "deep-learning": "deep_learning",

    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",
    "nlp": "nlp",
    "bert": "bert",
    "xgboost": "xgboost",

    "feature engineering": "feature_engineering",

    "statistics": "statistics",
    "stats": "statistics",

    "regression": "regression",
    "clustering": "clustering",

    "data-viz": "data_visualization",
    "data visualization": "data_visualization",
    "data viz": "data_visualization",
    "matplotlib": "data_visualization",
    "tableau": "data_visualization",

    "power-bi": "data_visualization",
    "power bi": "data_visualization",
    "powerbi": "data_visualization",

    "pandas": "pandas",
    "numpy": "numpy",

    # Web — Frontend
    "react": "react",
    "reacts": "react",
    "reactjs": "react",

    "vue": "vue",
    "vue.js": "vue",
    "vuejs": "vue",

    "redux": "redux",
    "tailwind": "tailwind",

    "html/css": "html_css",
    "html css": "html_css",
    "html": "html_css",
    "css": "html_css",

    "jest": "jest",
    "graphql": "graphql",

    # Web — Backend
    "node.js": "nodejs",
    "nodejs": "nodejs",
    "node js": "nodejs",

    "flask": "flask",

    "spring boot": "spring_boot",
    "springboot": "spring_boot",

    "rest api": "rest_api",
    "rest": "rest_api",
    "restapi": "rest_api",

    "microservices": "microservices",

    # Databases
    "sql": "sql",

    "mysql": "mysql",
    "mysq": "mysql",

    "postgresql": "postgresql",
    "postgres": "postgresql",

    "mongodb": "mongodb",
    "redis": "redis",

    # DevOps / Cloud
    "docker": "docker",

    "kubernetes": "kubernetes",
    "kubernates": "kubernetes",
    "k8s": "kubernetes",

    "ci/cd": "ci_cd",
    "cicd": "ci_cd",
    "ci cd": "ci_cd",

    "aws": "aws",

    # Mobile
    "android": "android",
    "firebase": "firebase",

    # CS Fundamentals
    "algorithms": "algorithms",
    "algoritms": "algorithms",

    "data structure": "data_structures",
    "data structures": "data_structures",

    "competitive programming": "competitive_programming",

    # Design
    "ui/ux": "ui_ux",
    "ui ux": "ui_ux",

    "figma": "figma",
}
