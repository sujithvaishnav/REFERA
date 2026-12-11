"""Ground-truth evaluation dataset for backend/uploads/3-B.Tech (AI&DS) Curriculum .pdf."""

curriculum_evaluation_data = [
    {
        "question": "How many total credits are required for B.Tech and B.Tech (Honours) in AI & DS?",
        "ground_truth": (
            "The B.Tech programme in AI & DS requires 144 total credits, and "
            "B.Tech. (Honours) requires 152 credits including 8 credits for the Honours Project."
        ),
        "expected_keywords": ["144", "152", "Honours"],
    },
    {
        "question": "What is the credit distribution across categories in the B.Tech AI & DS curriculum?",
        "ground_truth": (
            "The curriculum allocates 40 credits to Institute Core, 36 to Program Core, "
            "27 to Program Elective, 9 to Institute Elective, 24 to SSHAM, and 8 to BTP."
        ),
        "expected_keywords": ["Institute Core", "Program Core", "Program Elective", "SSHAM", "BTP"],
    },
    {
        "question": "What courses are taught in Semester 1 of B.Tech AI & DS?",
        "ground_truth": (
            "Semester 1 totals 20 credits and includes Computer Programming (ICS101), "
            "Discrete Structures and Matrix Algebra (IMA101), Overview of Computers Workshop (IEC101), "
            "Digital Logic Design (IEC102), Essential English (ISK101), and Foundations in Human Values and Ethics or Energy and Environment."
        ),
        "expected_keywords": ["ICS101", "IMA101", "IEC101", "IEC102", "ISK101"],
    },
    {
        "question": "Which courses are included in Semester 2 and what are its total credits?",
        "ground_truth": (
            "Semester 2 has 20 total credits and includes Probability and Statistics (IMA102), "
            "Data Structures and Algorithms (ICS201), Signals and Systems (IEC204), "
            "Computer Architecture, Operational Communication (ISK102), and SSHAM 2 & 3."
        ),
        "expected_keywords": ["IMA102", "ICS201", "IEC204", "Computer Architecture", "20"],
    },
    {
        "question": "What are the Program Core courses in Semester 3?",
        "ground_truth": (
            "The Program Core courses in Semester 3 are Advanced Data Structures and Algorithms, "
            "Database Management Systems, Machine Learning, and Seminar."
        ),
        "expected_keywords": ["Advanced Data Structures", "Database Management Systems", "Machine Learning", "Seminar"],
    },
    {
        "question": "What courses are offered in Semester 4 and how many total credits does it have?",
        "ground_truth": (
            "Semester 4 has 20 total credits and includes Computer and Communication Networks (IEC255), "
            "Deep Learning, Introduction to Data Analytics, Artificial Intelligence & Knowledge Representation, "
            "Advanced Communication Skills (ISK202), and SSHAM 7."
        ),
        "expected_keywords": ["IEC255", "Deep Learning", "Data Analytics", "Artificial Intelligence", "20"],
    },
    {
        "question": "What are the Program Core courses in Semester 5?",
        "ground_truth": (
            "The Program Core courses in Semester 5 are Operating Systems and Python for Data Science."
        ),
        "expected_keywords": ["Operating Systems", "Python for Data Science"],
    },
    {
        "question": "What Program Electives are listed in the B.Tech AI & DS curriculum?",
        "ground_truth": (
            "Program Electives include Advanced Deep Learning, Convex Optimization, Robotic Intelligence, "
            "Reinforcement Learning, Soft Computing and Evolutionary AI, Big Data Analytics, Computer Vision, "
            "and Natural Language Processing."
        ),
        "expected_keywords": ["Reinforcement Learning", "Computer Vision", "Natural Language Processing", "Big Data Analytics"],
    },
    {
        "question": "What topics are covered in the Machine Learning course syllabus?",
        "ground_truth": (
            "The Machine Learning syllabus covers Supervised Learning and Bayes decision theory, "
            "Parametric and Non-parametric density estimation including Maximum-likelihood and k nearest neighbor, "
            "and Linear models for Regression with gradient descent and bias-variance decomposition."
        ),
        "expected_keywords": ["Bayes decision theory", "Maximum-likelihood", "gradient descent", "bias-variance"],
    },
    {
        "question": "What are the main topics in the Reinforcement Learning elective?",
        "ground_truth": (
            "The Reinforcement Learning elective covers RL origin and terminologies, "
            "Markov Decision Processes with Bellman expectation and optimality equations, "
            "and Prediction and Control by Dynamic Programming."
        ),
        "expected_keywords": ["Markov", "Bellman", "Dynamic Programming", "Reinforcement Learning"],
    },
]
