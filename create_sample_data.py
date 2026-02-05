"""
Sample Data Generator for Resume Classification Project

This script creates sample resume data for testing the project
without requiring the Kaggle dataset.
"""

import os
import random
from pathlib import Path

# Set random seed for reproducibility
random.seed(42)

# Sample resume templates for different categories
RESUME_TEMPLATES = {
    "Software Engineer": [
        """John Doe
Software Engineer

SUMMARY:
Experienced software engineer with {years} years of experience in {languages}.
Proficient in {frameworks} and cloud platforms like {cloud}.

EXPERIENCE:
- Senior Software Engineer at {company1} ({start1}-Present)
- Software Engineer at {company2} ({start2}-{end2})

SKILLS:
{languages}
{frameworks}
{cloud}
""",
        """Jane Smith
Full Stack Developer

EXPERIENCE:
{years} years of full-stack development experience.
Expertise in building scalable web applications using {frameworks}.
Strong background in {languages} and database management.

PROJECTS:
- Led development of e-commerce platform serving 1M+ users
- Built microservices architecture using Docker and Kubernetes

SKILLS:
{languages}, {frameworks}, PostgreSQL, AWS
""",
    ],
    "Data Scientist": [
        """Alice Johnson
Data Scientist

EDUCATION:
PhD in Computer Science, Machine Learning specialization

EXPERIENCE:
{years} years of experience in data science and machine learning.
Expert in {ml_skills} and statistical analysis.

PROJECTS:
- Developed predictive models for customer churn (95% accuracy)
- Built NLP pipeline for sentiment analysis

SKILLS:
Python, TensorFlow, PyTorch, SQL, {ml_skills}
""",
        """Bob Williams
Machine Learning Engineer

SUMMARY:
Data scientist with expertise in {ml_skills} and deep learning.
Published researcher with {years} years of industry experience.

EXPERIENCE:
- Senior ML Engineer at AI Company ({start1}-Present)
- Data Analyst at Tech Corp ({start2}-{end2})

SKILLS:
Python, {ml_skills}, Computer Vision, NLP
""",
    ],
    "Project Manager": [
        """Carol Davis
Project Manager

CERTIFICATIONS:
PMP, Agile Certified Practitioner

EXPERIENCE:
{years} years of IT project management experience.
Led cross-functional teams of up to {team_size} members.

KEY ACHIEVEMENTS:
- Delivered projects on time and under budget
- Improved team productivity by 40%

METHODOLOGIES:
Agile, Scrum, Waterfall, Kanban
""",
        """David Miller
Technical Project Manager

SUMMARY:
Experienced project manager with background in software development.
{years} years managing complex technical projects.

EXPERIENCE:
- Managed $2M annual software development budget
- Coordinated with stakeholders across 5 time zones

SKILLS:
Project Planning, Risk Management, Stakeholder Management
""",
    ],
    "Marketing Manager": [
        """Eva Brown
Marketing Manager

EXPERIENCE:
{years} years in digital marketing and brand management.
Expert in {marketing_skills}.

ACHIEVEMENTS:
- Increased brand awareness by 150%
- Grew social media following to 500K+

SKILLS:
SEO, SEM, Social Media Marketing, Content Strategy, Analytics
""",
    ],
    "Financial Analyst": [
        """Frank Wilson
Financial Analyst

EDUCATION:
MBA, CFA Charterholder

EXPERIENCE:
{years} years in financial analysis and investment banking.
Expert in financial modeling and valuation.

SKILLS:
Financial Modeling, Valuation, Excel VBA, Python, SQL
""",
    ],
    "Human Resources": [
        """Grace Lee
HR Specialist

CERTIFICATIONS:
SHRM-CP, PHR

EXPERIENCE:
{years} years in human resources and talent acquisition.
Expert in recruiting and employee relations.

SKILLS:
Recruiting, Employee Relations, HRIS, Performance Management
""",
    ],
    "UX Designer": [
        """Henry Taylor
UX Designer

PORTFOLIO:
www.uxportfolio.com

EXPERIENCE:
{years} years in user experience design.
Proficient in {design_tools}.

PROJECTS:
- Redesigned e-commerce checkout flow (30% conversion increase)
- Created design system for enterprise software

SKILLS:
User Research, Wireframing, Prototyping, {design_tools}
""",
    ],
    "DevOps Engineer": [
        """Ivy Anderson
DevOps Engineer

EXPERIENCE:
{years} years in DevOps and cloud infrastructure.
Expert in {devops_skills}.

SKILLS:
AWS, Docker, Kubernetes, Terraform, CI/CD, {devops_skills}
""",
    ],
    "Sales": [
        """Jack Thompson
Sales Representative

EXPERIENCE:
{years} years in B2B sales and business development.
Consistently exceeded sales targets by 150%+.

ACHIEVEMENTS:
- Top performer 3 consecutive years
- $5M+ revenue generated

SKILLS:
CRM, Negotiation, Client Relations, Sales Strategy
""",
    ],
    "Operations Manager": [
        """Karen White
Operations Manager

EXPERIENCE:
{years} years in operations and supply chain management.
Expert in process optimization and lean manufacturing.

SKILLS:
Supply Chain, Process Optimization, Inventory Management, ERP
""",
    ],
}

# Skill variations
SKILL_VARIATIONS = {
    "languages": ["Python", "Java", "JavaScript", "C++", "Ruby", "Go", "Rust"],
    "frameworks": ["Django", "React", "Spring Boot", "Flask", "Express.js", ".NET"],
    "cloud": ["AWS", "Azure", "GCP", "Google Cloud Platform"],
    "ml_skills": ["Neural Networks", "NLP", "Computer Vision", "Reinforcement Learning"],
    "marketing_skills": ["SEO", "Content Marketing", "Email Marketing", "Analytics"],
    "design_tools": ["Figma", "Sketch", "Adobe XD", "InVision"],
    "devops_skills": ["Jenkins", "GitLab CI", "Ansible", "Prometheus"],
    "companies": ["Google", "Microsoft", "Amazon", "Meta", "Apple", "Netflix"],
    "years": ["3", "5", "7", "10"],
    "team_size": ["10", "15", "20", "25"],
}


def generate_random_resume(category: str) -> str:
    """Generate a random resume for a given category."""
    templates = RESUME_TEMPLATES.get(category, RESUME_TEMPLATES["Software Engineer"])
    template = random.choice(templates)
    
    # Generate random values for template variables
    years = random.choice(SKILL_VARIATIONS["years"])
    start1 = "2020"
    start2 = "2018"
    end2 = "2020"
    team_size = random.choice(SKILL_VARIATIONS["team_size"])
    company1 = random.choice(SKILL_VARIATIONS["companies"])
    company2 = random.choice(SKILL_VARIATIONS["companies"])
    
    # Format template
    resume = template.format(
        years=years,
        languages=", ".join(random.sample(SKILL_VARIATIONS["languages"], min(3, len(SKILL_VARIATIONS["languages"])))),
        frameworks=", ".join(random.sample(SKILL_VARIATIONS["frameworks"], min(2, len(SKILL_VARIATIONS["frameworks"])))),
        cloud=", ".join(random.sample(SKILL_VARIATIONS["cloud"], 2)),
        ml_skills=", ".join(random.sample(SKILL_VARIATIONS["ml_skills"], 2)),
        marketing_skills=", ".join(random.sample(SKILL_VARIATIONS["marketing_skills"], 3)),
        design_tools=", ".join(random.sample(SKILL_VARIATIONS["design_tools"], 2)),
        devops_skills=", ".join(random.sample(SKILL_VARIATIONS["devops_skills"], 2)),
        company1=company1,
        company2=company2,
        start1=start1,
        start2=start2,
        end2=end2,
        team_size=team_size,
    )
    
    return resume


def create_sample_data(output_dir: str = "data/raw", samples_per_category: int = 50):
    """Create sample resume data for all categories."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Creating sample data in {output_dir}...")
    print(f"Samples per category: {samples_per_category}")
    print("-" * 50)
    
    total_samples = 0
    
    for category, templates in RESUME_TEMPLATES.items():
        category_dir = output_path / category
        category_dir.mkdir(exist_ok=True)
        
        print(f"Creating {samples_per_category} samples for {category}...")
        
        for i in range(samples_per_category):
            resume = generate_random_resume(category)
            
            # Save resume
            filename = f"resume_{i+1}.txt"
            filepath = category_dir / filename
            
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(resume)
        
        total_samples += samples_per_category
    
    print("-" * 50)
    print(f"Total samples created: {total_samples}")
    print(f"Categories: {len(RESUME_TEMPLATES)}")
    
    return total_samples


def create_sample_csv(output_path: str = "data/resumes.csv", samples_per_category: int = 50):
    """Create sample data as CSV file."""
    try:
        import pandas as pd
    except ImportError:
        print("\nSkipping CSV creation (pandas not installed)")
        return None
    
    data = []
    
    print(f"\nCreating CSV data in {output_path}...")
    
    for category in RESUME_TEMPLATES.keys():
        for i in range(samples_per_category):
            resume = generate_random_resume(category)
            data.append({
                'Resume': resume,
                'Category': category
            })
    
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    
    print(f"CSV file created with {len(df)} samples")
    print(f"Categories: {df['Category'].nunique()}")
    
    return df


if __name__ == "__main__":
    # Create directory-based data
    create_sample_data("data/raw", samples_per_category=50)
    
    # Create CSV data
    create_sample_csv("data/resumes.csv", samples_per_category=50)
    
    print("\n[OK] Sample data created successfully!")
    print("\nTo train the model, run:")
    print("  python train.py --data_dir data/raw")
    print("\nOr with CSV data:")
    print("  python train.py --data_dir data")
