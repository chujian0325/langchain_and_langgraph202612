from pydantic import BaseModel, field_validator, ValidationError

class PydanticState(BaseModel):
    name: str
    mood: str #"高兴"or"悲伤”

    @field_validator('mood')
    @classmethod
    def validate_mood(cls, value):
        #确保mood是“快乐”或“悲伤”
        if value not in ["高兴","悲伤"]:
            raise ValueError("mood 值必须是'高兴’或 ‘悲伤'")
        return value

try:
    state = PydanticState(name="Ronnie",mood="失望")
except ValidationError as e:
    print("Validation Error", e)

"""
Validation Error 1 validation error for PydanticState
mood
  Value error, mood 值必须是'高兴’或 ‘悲伤' [type=value_error, input_value='失望', input_type=str]
"""