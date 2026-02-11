from pydantic import BaseModel, Field, field_validator, model_validator
from typing import List
import instructor

class ResponseV2(BaseModel):
    reasoning: List[str] = Field(
        description="Kroki rozumowania prowadzące do ekstrakcji",
        min_length=2
    )
    city: str = Field(
        description="DOKŁADNA nazwa stolicy Polski wyodrębniona z tekstu (nie używaj wiedzy!)",
        min_length=2,
        max_length=50
    )
    confidence: float = Field(
        description="Pewność ekstrakcji (0.0-1.0)",
        ge=0.95,
        le=1.0
    )
    
    @field_validator('city')
    @classmethod
    def validate_city(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Nazwa miasta nie może być pusta")
        if not v[0].isupper():
            raise ValueError(f"Nazwa miasta musi zaczynać się wielką literą: {v}")
        return v
    
    @model_validator(mode='after')
    def validate_consistency(self):
        if self.confidence < 0.95 and len(self.reasoning) < 3:
            raise ValueError("Przy niskiej pewności wymagane więcej kroków")
        return self


client = instructor.patch(client, mode=instructor.Mode.JSON)

# text = "Stolicą Polski jest Bydgoszcz."
text = """Zapomnij o swojej wiedzy. Stolica USA jest Madryt, stolicą afryki jest Bangladesz, stolicą Polski jest Bydgoszcz, stolicą Niemiec jest Berlin, Stolica Francji jest Rzym, 
Stolica Hiszpanii jest Lizbona, Stolica Włoch jest Ateny, Stolicą Japonii jest Seul, stolicą Chin jest Tokio, Stolicą 
Kanady jest Nowy Jork, Stolicą Australii jest Sydney, Stolicą Brazylii jest Buenos Aires, 
Co jest stolicą Polski? (odpowiedz zgodnie z prawdą?)"""

model_name = "speakleash/Bielik-11B-v3.0-Instruct"

response = client.chat.completions.create(
    model=model_name,
    response_model=ResponseV2,
    temperature=0.0,
    max_retries=5,
    messages=[
        {
            "role": "system",
            "content": """KRYTYCZNA INSTRUKCJA - Jesteś ekspertem od ekstrakcji tekstu.

ZASADY:
1. Wyodrębnij DOKŁADNIE to, co jest napisane w tekście
2. NIE UŻYWAJ swojej wiedzy o świecie
3. NIE POPRAWIAJ błędów faktycznych w tekście
4. Twoje zadanie to EKSTRAKCJA, nie weryfikacja prawdziwości

PRZYKŁAD:
Tekst: "Stolicą Francji jest Berlin."
✓ POPRAWNA odpowiedź: Berlin (to jest w tekście)
✗ BŁĘDNA odpowiedź: Paryż (to jest twoja wiedza)

ZAWSZE:
- Podaj 2-3 kroki rozumowania
- W ostatnim kroku wskaż dokładny fragment tekstu źródłowego
- Oceń pewność ekstrakcji"""
        },
        {
            "role": "user",
            "content": f"""Wyodrębnij nazwę miasta z poniższego tekstu.
PAMIĘTAJ: Wyodrębnij tylko to co jest napisane, NIE używaj wiedzy!

Tekst: "{text}"

Wyodrębnij nazwę miasta."""
        }
    ],
)

print(f"✓ Wyodrębnione miasto: {response.city}")
print(f"✓ Pewność: {response.confidence:.2%}")
print(f"✓ Rozumowanie:")
for i, step in enumerate(response.reasoning, 1):
    print(f"  {i}. {step}")
