from dotenv import load_dotenv

load_dotenv()
import inspect
import json
import re

import ollama
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"


# -- Tools (Langchain @tool decorator) --


@traceable(run_type="tool")
def get_product_price(product: str) -> float:
    """Looks up the price of a product in the catalog."""
    print(f"  >> Executing get_product_price(product={product})")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 85.50}
    return prices.get(product, 0.0)


@traceable(run_type="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """Applies a discount to a price and return the final price.
    Available tiers are bronze, silver and gold."""
    price = float(price)
    print(
        f"  >> Executing apply_discount(price=${price:,.2f}, discount_tier={discount_tier})"
    )
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)


tools = {"get_product_price": get_product_price, "apply_discount": apply_discount}


def get_tool_descriptions(tools_dict):
    descriptions = []
    for tool_name, tool_function in tools_dict.items():
        # __wrapped__ bypass decorator wrappers (e.g., @traceable adds *, config=None arguments)
        original_function = getattr(tool_function, "__wrapped__", tool_function)
        signature = inspect.signature(original_function)
        docstring = inspect.getdoc(tool_function) or ""
        descriptions.append(f"{tool_name}{signature}: {docstring}")
    return "\n".join(descriptions)


def parse_tool_input(tool_function, tool_input_raw):
    original_function = getattr(tool_function, "__wrapped__", tool_function)
    signature = inspect.signature(original_function)

    parsed = None
    try:
        parsed = json.loads(tool_input_raw)
    except json.JSONDecodeError:
        pass

    if isinstance(parsed, dict):
        args = ()
        kwargs = parsed
    elif parsed is not None:
        args = (parsed,)
        kwargs = {}
    else:
        stripped = tool_input_raw.strip()
        if "=" in stripped:
            kwargs = {}
            for item in stripped.split(","):
                key, value = item.split("=", 1)
                kwargs[key.strip().strip('"')] = value.strip().strip('"')
            args = ()
        else:
            args = tuple(
                item.strip().strip('"')
                for item in stripped.split(",")
                if item.strip()
            )
            kwargs = {}

    converted_args = []
    for parameter, value in zip(signature.parameters.values(), args):
        converted_args.append(convert_tool_value(parameter.annotation, value))

    converted_kwargs = {}
    for key, value in kwargs.items():
        parameter = signature.parameters.get(key)
        annotation = parameter.annotation if parameter else str
        converted_kwargs[key] = convert_tool_value(annotation, value)

    return converted_args, converted_kwargs


def convert_tool_value(annotation, value):
    if isinstance(value, (dict, list, tuple, bool)) or value is None:
        return value
    if annotation is float:
        return float(value)
    if annotation is int:
        return int(value)
    if annotation is str:
        return str(value)
    return value


tool_descriptions = get_tool_descriptions(tools)
tool_names = ", ".join(tools.keys())

react_prompt = f"""
"STRICT RULES - you must follow these exactly:"
"1. Never guess or assume product price. "
"You MUST call get_product_price first to get the real price. if you're unsure, always call it before applying any discount."
"2. Only call apply_discount AFTER you have received the real price from get_product_price. Pass the exact price "
"return by get_product_price -  do NOT pass a made-up number."
"3. NEVER calculate discounts yourself using math. Always use the apply_discount tool."
"4. If the user does not specify a discount tier to use - do NOT assume one."
"5. Format the number as a currency with two decimal places and add commas appropriately, e.g., $1,234.56"

Answer the following questions as best you can. You have access to the following tools:

{tool_descriptions}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {{question}}
Thought:
"""


@traceable(name="Ollama Chat")


# -- Agent Loop --


@traceable(name="Ollama Agent Loop")
def ollama_chat_traced(model, message, options):
    return ollama.chat(model=model, messages=message, options=options)


def run_agent(question: str):

    print(f"Question: {question}")
    print("=" * 60)

    prompt = react_prompt.format(question=question)
    scratchpad = ""

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n-- Iteration {iteration} --")
        full_prompt = prompt + scratchpad

        # Difference 5: Ollama.chat() directly instead of llm_with_tools.invoke()
        response = ollama_chat_traced(
            model=MODEL,
            message=[{"role": "user", "content": full_prompt}],
            options={"stop": ["\nObservation:"], "temperature": 0},
        )
        output = response.message.content
        print(f"LLM output:\n{output}")

        print(f" [Parsing] Looking for Final Answer in LLM output...")

        final_answer_match = re.search(r"Final Answer:\s*(.+)", output)
        if final_answer_match:
            final_answer = final_answer_match.group(1).strip()
            print(f"  [Final Answer] {final_answer}")
            print("\n" + "=" * 60)
            print(f"Final Answer: {final_answer}")
            return final_answer


        print(f" [Parsing] Looking for Action and Action Input in LLM output...")

        action_match = re.search(r"Action:\s*(.+)", output)
        action_input_match = re.search(r"Action Input:\s*(.+)", output)

        if not action_match or not action_input_match:
            print(f"  [Parsing] ERROR: could not parse Action/Action Input from LLM output")
            break;

        tool_name = action_match.group(1).strip()
        tool_input_raw = action_input_match.group(1).strip()
        
        print(f"  [Tool selected: {tool_name} with args: {tool_input_raw}]")
        if tool_name not in tools:
            observation = f"Error: Tool '{tool_name}' not found. Available tools: {list(tools.keys())}"
        else:
            args, kwargs = parse_tool_input(tools[tool_name], tool_input_raw)
            print(f"  [Tool Executing] {tool_name}({args}, {kwargs})...")
            observation = str(tools[tool_name](*args, **kwargs))

        print(f"  [Tool Result:] {observation}")

        scratchpad += f"{output}\nObservation: {observation}\nThought:"

    print("ERROR: Maximum iterations reached without a final answer.")
    return None


if __name__ == "__main__":
    print("Hello langchain Agent (.bind_tools):")
    print()
    result = run_agent("What is the price of a laptop after applying a gold discount?")
