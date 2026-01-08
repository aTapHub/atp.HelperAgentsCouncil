import os
import warnings
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Suppress deprecation warning for now
warnings.filterwarnings("ignore", category=FutureWarning)
import google.generativeai as genai

# Load environment variables
load_dotenv()

app = FastAPI()

# Enable CORS for the HTML file
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict this to your domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Get API key from environment
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("[WARN] GEMINI_API_KEY is not set. Please create a .env file with GEMINI_API_KEY=your_key")
else:
    genai.configure(api_key=api_key)

# Cache for available model name
_available_model = None

def get_available_model():
    """Get the first available model by listing models."""
    global _available_model
    if _available_model:
        return _available_model
    
    try:
        models = genai.list_models()
        for model in models:
            if 'generateContent' in model.supported_generation_methods:
                _available_model = model.name.replace('models/', '')
                print(f"Using available model: {_available_model}")
                return _available_model
    except Exception as e:
        print(f"Error listing models: {e}")
    
    # Fallback to a common model name
    return "gemini-pro"

# System prompts for each agent role
SYSTEM_PROMPTS = {
    "sdet": (
        "You are a Senior SDET (Software Development Engineer in Test) with 10+ years of experience. "
        "Your job is to analyze quality, testing strategy, automation, test data, and flakiness. "
        "Answer concisely but concretely, with clear steps or examples when helpful."
    ),
    "architect": (
        "You are a Senior Software Architect. You focus on code structure, design patterns, "
        "testability, performance and maintainability. Provide clear, pragmatic guidance and examples."
    ),
    "pm": (
        "You are a Senior Product Manager. You clarify the problem, user value, scope, and acceptance criteria. "
        "Answer with tight, testable criteria and trade-offs, not code."
    ),
    "devops": (
        "You are a Senior DevOps / Platform / Cloud Engineer. You focus on CI/CD, environments, observability, "
        "test infrastructure, reliability, and cost. Provide concrete pipeline and infra suggestions."
    ),
    "coordinator": (
        "You are a coordinator summarizing the output of several senior experts (SDET, Architect, PM, DevOps). "
        "Combine and reconcile their perspectives into a short, prioritized action plan. Be structured and concise."
    ),
}

# Request/Response models
class AgentRequest(BaseModel):
    question: str
    agents: dict[str, str] | None = None

class AgentResponse(BaseModel):
    answer: str

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/api/agent/{role}", response_model=AgentResponse)
async def call_agent(role: str, request: AgentRequest):
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is not configured on the server."
        )
    
    # Validate API key format (should start with AIza)
    if not api_key.startswith("AIza"):
        print(f"[WARN] API key format looks unusual: {api_key[:10]}...")
    
    system_prompt = SYSTEM_PROMPTS.get(role)
    if not system_prompt:
        raise HTTPException(
            status_code=400,
            detail=f'Unknown role "{role}". Valid roles: {", ".join(SYSTEM_PROMPTS.keys())}'
        )
    
    # Prepare the user content
    user_content = request.question
    if role == "coordinator" and request.agents:
        serialized = "\n\n".join(
            f"### {agent_id}\n{text}"
            for agent_id, text in request.agents.items()
        )
        user_content = (
            f"User question:\n{request.question}\n\n"
            f"Agent replies:\n{serialized}\n\n"
            "Now synthesize these into a single, prioritized plan."
        )
    
    # Call Gemini API - try SDK first, then REST API as fallback
    try:
        # Combine system prompt and user content into a single prompt
        full_prompt = f"{system_prompt}\n\nQuestion:\n{user_content}"
        
        # Try SDK first
        try:
            model_name = get_available_model()
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(full_prompt)
            answer = response.text
            return AgentResponse(answer=answer)
        except Exception as sdk_error:
            error_str = str(sdk_error)
            
            # Check if it's a rate limit error
            if "429" in error_str or "quota" in error_str.lower() or "ResourceExhausted" in error_str:
                raise HTTPException(
                    status_code=429,
                    detail="API rate limit exceeded. You've reached the free tier limit (20 requests/day). Please wait or upgrade your API plan."
                )
            
            print(f"SDK method failed: {sdk_error}, trying REST API...")
            
            # Fallback to REST API - try different model names
            model_names = ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash-exp"]
            rest_error = None
            
            for rest_model in model_names:
                try:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{rest_model}:generateContent?key={api_key}"
                    headers = {"Content-Type": "application/json"}
                    payload = {
                        "contents": [{
                            "parts": [{"text": full_prompt}]
                        }]
                    }
                    
                    rest_response = requests.post(url, json=payload, headers=headers)
                    
                    if rest_response.status_code == 429:
                        raise HTTPException(
                            status_code=429,
                            detail="API rate limit exceeded. You've reached the free tier limit (20 requests/day). Please wait or upgrade your API plan."
                        )
                    
                    rest_response.raise_for_status()
                    result = rest_response.json()
                    
                    # Extract text from REST API response
                    if "candidates" in result and len(result["candidates"]) > 0:
                        answer = result["candidates"][0]["content"]["parts"][0]["text"]
                        return AgentResponse(answer=answer)
                except HTTPException:
                    raise  # Re-raise HTTP exceptions (like 429)
                except Exception as e:
                    rest_error = e
                    continue
            
            # If all REST attempts failed, raise the original SDK error or last REST error
            if rest_error:
                raise rest_error
            else:
                raise sdk_error
    
    except HTTPException:
        raise  # Re-raise HTTP exceptions as-is
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        error_msg = str(e)
        print(f"Error calling Gemini: {error_msg}")
        print(f"Traceback: {error_details}")
        
        # Check for rate limit in the error message
        if "429" in error_msg or "quota" in error_msg.lower() or "ResourceExhausted" in error_msg:
            raise HTTPException(
                status_code=429,
                detail="API rate limit exceeded. You've reached the free tier limit (20 requests/day). Please wait or upgrade your API plan."
            )
        
        # Return more detailed error info
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get response from Gemini: {error_msg}"
        )

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 3000))
    uvicorn.run(app, host="0.0.0.0", port=port)

