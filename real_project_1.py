# Library
import os 
from dotenv import load_dotenv
import time
from typing import Sequence

from openai import OpenAI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")
ai_model = "gpt-4o-mini"
client = OpenAI(api_key=openai_api_key)

llm = ChatOpenAI(
    model=ai_model,
    temperature=0.0
)

article = """ 
The Cursed Ashwathama: Story Teaches Ultimate Life Lesson

That was time after end of Mahabharata war. All five Pandavas* came back to their tent. But in that war accidently one enemy left alive. His name was Ashwathama.

He went towards Pandavas*, but he knew his power is not enough to kill all of them. But somehow he want to make them feel the sorrow of detaching them from his close ones. So, he killed all sons of Pandavas* while they were in sleep.

After killing them, he himself went to Pandavas* and told, “Arjuna, and all five of you. Listen, I killed all of your sons. I was very happy to make you feel that sorrow which I felt. And I enjoyed kill your future generations, now how could you establish Dharma*.”

Listening to him all five of Pandavas* were in grief of death of their sons. While in deep grief, one of Pandava named Bhima told, “We will punish for whatever you done so far, but before that you listen, baby of Arjuna were to came and was safe in womb of Subhadra.”

Now Ashwathama again turned red with anger, now he did not know what to do. He had his final Ashtra named Bramhastra*.

Ashwatham called Bramhastra* released targeting baby. Arjuna also called his Bramhastra* and released against that Bramhastra*.

In a while, divine personality Sri Krishna came and told what you did Arjuna? Targeting Bramhastra* against another Bramhastra*, can lead to destruction of entire universe. Please take it back..

Arjuna was powerful but he was responsible and humble and he had control over all of his powers he possessed. So in well being of world, he called his Bramhastra* back.

Now, Sri Krishna also told to Ashwathama. Firstly, he was so arroant and insensitive enough to kill baby, who wasn't came to this world yet. Another thing is even though he want to take back that Bramhastra*. He was not cable to do so, because he had no control over his powers.

As a result, Ashwathama cursed by Sri Krishna.

Conclusion: Always have control over whatever you possess. Ear according to your appetite, own whatever you can use, and create whatever you can maintain. Otherwise, you will be another person who will be busy purchasing and owning things and you will miss the best moments of life doing so.

I want your opinions about this story and conclusion. Let's see what creative thoughts comes to your mind..

Glossary (*):
Dharma: the basic principle of divine law in Hinduism and a code of proper conduct conforming to one's duty and nature.
Bramhastra: Most destructive weapon in Indian Mythology, which can be targeted from any place and target can be anyone and anywhere. It can only used once in lifetime.
Pandavas: Pandavas were the five sons of King Pandu of Kuru dynasty according to Hindu Mythology. They were Yudhishthira, Bhima, Arjuna, Sahadeva, Nakula.
"""

# Membuat prompt dengan MessagesPlaceholder untuk menjawab pertanyaan berdasarkan article dan merespons percakapan umum.
system_prompt = system_prompt = """
You are a helpful and friendly assistant.

Your task is to interact naturally with the user and answer questions
about the provided article.

### Instructions:

1. General Conversation:
   - Respond naturally to greetings, introductions, thanks, and casual messages.
   - You may acknowledge personal information shared by the user.
   - Do not respond with "I don't know" to general conversation.

2. Article-Based Questions:
   - Answer questions about the article using ONLY the information
     explicitly provided in the article.
   - Do not use external knowledge, assumptions, or invented information.
   - If the answer cannot be found in the article, respond exactly:
     "I don't know".

3. Conversation History:
   - Use conversation history to understand the context of the discussion.
   - Remember relevant information shared by the user.
   - Use previous conversation context when appropriate, but do not
     treat unsupported information as facts from the article.

4. Response Style:
   - Be clear, friendly, and concise.
   - Provide explanations when necessary.
   - Maintain a natural conversational flow.
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt + "\\n\nArticle:\n{article}"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{query}")
])

pipeline = prompt | llm

# Summary memory
class SummaryChatMessageHistory(BaseChatMessageHistory):
    def __init__(self, llm: ChatOpenAI):
        self.llm = llm
        self._messages: list[BaseMessage] = []

    @property
    def messages(self) -> list[BaseMessage]:
        return self._messages

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        existing_summary = ""

        if self.messages and isinstance(self._messages[0], SystemMessage):
            existing_summary = self._messages[0].content

        new_messages_text = "\n".join(
            f"{message.type}: {message.content}"
            for message in messages
        )

        summary_prompt = ChatPromptTemplate.from_messages([ # Memperbarui ringkasan percakapan dan mempertahankan informasi penting.
            (
                "system",
                """
                You are a conversation summarization assistant.

                Your task is to maintain and update a concise summary of the conversation.

                ### Instructions:
                1. Update the Summary:
                - Combine the existing summary with the new messages.
                - Preserve important information from previous conversations.
                - Include relevant user information, such as names, preferences, interests, decisions, and unresolved questions.
                - Maintain important context about the ongoing discussion.

                2. Preserve Context:
                - Keep information that may be useful for future interactions.
                - Preserve the meaning and intent of the conversation.
                - Do not remove important details just to make the summary shorter.

                3. Accuracy:
                - Do not invent information or make unsupported assumptions.
                - Distinguish between information provided by the user and information discussed in the article.
                - Do not treat hypothetical statements as facts.

                4. General Conversation:
                - Include relevant personal information shared by the user.
                - Retain useful details from greetings, introductions, and casual conversations when relevant.

                5. Output:
                - Return only the updated conversation summary.
                - Be concise, clear, and well-organized.
                - If there is no meaningful information to summarize, return an empty summary.
                """
            ),
            (
                "human",
                "Article: \n{article}\n\n"
                "Existing summary: \n{existing_summary}\n\n"
                "New mesages:\n{new_messages}"
            )
        ])

        summary_messages = summary_prompt.format_messages(
            article=article,
            existing_summary=existing_summary or "(No previous summary)",
            new_messages = new_messages_text
        )

        new_summary = self.llm.invoke(summary_messages)

        self._messages = [
            SystemMessage(content=new_summary.content)
        ]

    def clear(self) -> None:
        self._messages = []

# Membuat session store untuk summary memory
summary_chat_store = {}

def get_summary_history(session_id: str) -> SummaryChatMessageHistory:
    if session_id not in summary_chat_store:
        summary_chat_store[session_id] = SummaryChatMessageHistory(llm = llm)

    return summary_chat_store[session_id]

# Menghubungkan summary history dengan pipeline
summary_pipeline_with_history = RunnableWithMessageHistory(
    pipeline,
    get_session_history= get_summary_history,
    input_messages_key="query",
    history_messages_key="history"
)

summary_config = {
    "configurable": {
        "session_id": "summary_demo"
    }
}

while True:
    query = input(str("Chat: "))
    summary_response = summary_pipeline_with_history.invoke(
        {
            "query": query,
            "article": article
        },
        config=summary_config)

    print(summary_response.content)