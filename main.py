import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from operator import itemgetter
load_dotenv()

print("Initializing components...")
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview",
    output_dimensionality=1536,
)
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
)

vectorstore = PineconeVectorStore(
    embedding=embeddings,
    index_name=os.environ["INDEX_NAME"],
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

prompt_template = ChatPromptTemplate.from_template(
    """
    Answer the question based only on the following context:
    {context}

    Question: {question}

    Provide a detailed answer:
    """
)

def format_docs(docs):
    """Format retreival documents into a single string."""
    return "\n\n".join([doc.page_content for doc in docs])


# ==================================
# IMPLEMENTATION 1: Without LCEL   |
# ==================================
def retrieval_chain_without_lcel(query: str):
    """
    Simple retrieval chain without LCE.
    Manually retrieves documents, formats them and generates a response.

    Limitations:
    - Manual step-by-step execution
    - No built-in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose an error-prone
    """
    #step 1: Retrieve relevant documents
    docs = retriever.invoke(query)

    #step 2: Format documents into context string
    context  = format_docs(docs)

    #step 3: Format the prompt with context and question
    messages = prompt_template.format_messages(
        context=context,
        question=query
    )

    #step 4: Invoke LLM with formatted messages
    response = llm.invoke(messages)

    #step 5: Return the context
    return response.content


# =============================================================
# IMPLEMENTATION 2: With LCEL (LangChain Execution Layer)  |
# =============================================================
def create_retrieval_chain_with_lcel():
    """
    Creates a retrieval chain using the LCEL (LangChain Execution Layer).
    Returns a chain that can be invoked with ("question": "...")

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Better integratinos with LangChain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared and composed with other chains
    - Better debugging: LangChain provides better observability tools
    """

    retrieval_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return retrieval_chain
    

if __name__ == "__main__":
    print("Retrieving...")

    # Query
    
    query = "What is Pinecone in machine learning?"
    # ==========================================================
    # Option 0: Raw invocation without RAG                     |
    # ==========================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 0: Raw LLM Invocation (No RAG)")
    print("=" * 70)
    result_row = llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")
    print(result_row.content[0]["text"])

    # ==========================================================
    # Option 1: Use Implementation without LCE                 |
    # ==========================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 1: Without LCE")
    print("=" * 70)
    result_row_without_lcel = retrieval_chain_without_lcel(query)
    print("\nAnswer:")
    print(result_row_without_lcel[0]["text"])

    # ==========================================================
    # Option 2: Use Implementation with LCE                    |
    # ==========================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 2: With LCE - Better Approach")
    print("=" * 70)
    print("Why LCEL is better:")
    print("- More concise and declarative")
    print("- Built-in streaming: chain.stream()")
    print("- Built-in async: chain.ainvoke()")
    print("- Easy to compose with other chains")
    print("- Better for production use")
    print("=" * 70)
    chain_with_lcel = create_retrieval_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question": query})
    print("\nAnswer:")
    print(result_with_lcel)