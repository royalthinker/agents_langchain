# agents_langchain
from langchain.agents import initialize_agent, Tool
from langchain.llms import FakeListLLM
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# Simulated product database
product_database = {
    "Kids Makeup Set": { "Stock": 10, "Price": 22.90},
    "Toy Car": {"Stock": 5, "Price": 15.00},
    "Toy Robot": {"Stock": 0, "Price": 30.00}  #Out of stock
}

# Tool 1: Check product availablility
def check_product(product_name: str) -> str:
  if product_name in product_database and product_database[product_name]["Stock"] > 0:
        return f"{product_name} is available! {product_database[product_name]['Stock']} in stock, price: £{product_database[product_name]['Price']}."
  else:
        return f"Sorry, {product_name} is either out of stock or defective."

# Tool 2: Confirm order or suggest alternative
def confirm_order(input_str: str) -> str:
  product_name, customer_name = input_str.split(",")
  product_name = product_name.strip()
  customer_name = customer_name.strip()
  availability = check_product(product_name)
  if "available" in availability.lower():
    return f"{customer_name}, your order for {product_name} is confirmed! {availability}"
  else:
    return f"{customer_name}, sorry! {availability} Would you like an alternative product or a refund?"

# Define tools for the agent
tools = [
    Tool(
        name="CheckProduct",
        func=check_product,
        description="Check if a product is available in stock."
    ),
    Tool(
        name="ConfirmOrder",
        func=confirm_order,
        description="Confirm the order or suggest alternatives. Input format: 'product_name, customer_name'."
    )
]


# Fake LLM for simulation (since Colab may not have API access)
responses = [
    "Action: CheckProduct\nAction Input: Kids Makeup Set",
    "Observation: Kids Makeup Set is available! 10 in stock, price: £22.90.",
    "Action: ConfirmOrder\nAction Input: Kids Makeup Set, ROYAL THiNKER",
    "Observation: ROYAL THiNKER, your order for Kids Makeup Set is confirmed! Kids Makeup Set is available! 10 in stock, price: £22.90.",
    "Final Answer: ROYAL THiNKER, your order for Kids Makeup Set is confirmed! Kids Makeup Set is available! 10 in stock, price: £22.90.",

    "Action: CheckProduct\nAction Input: Toy Robot",
    "Observation: Sorry, Toy Robot is either out of stock or defective.",
    "Action: ConfirmOrder\nAction Input: Toy Robot, ROYAL THiNKER",
    "Observation: ROYAL THiNKER, sorry! Sorry, Toy Robot is either out of stock or defective. Would you like an alternative product or a refund?",
    "Final Answer: ROYAL THiNKER, sorry! Sorry, Toy Robot is either out of stock or defective. Would you like an alternative product or a refund?"
]
llm = FakeListLLM(responses=responses)

# Initialize the agent
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent_type="zero-shot-react-description",
    verbose=True,
    handle_parsing_errors=True
)

# Agentic workflow: Run the agent with a user query
def agentic_workflow(product_name: str, customer_name: str):
  query = f"Check if {product_name} is available and confirm the order for {customer_name}."
  result = agent.run(query)
  print(result)

# Test the workflow
agentic_workflow("Kids Makeup Set", "ROYAL THiNKER")
agentic_workflow("Toy Robot", "ROYAL THiNKER")
