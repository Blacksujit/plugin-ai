package io.kestra.plugin.ai.rag;

import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceLock;

import io.kestra.core.context.TestRunContextFactory;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.core.utils.IdUtils;
import io.kestra.plugin.ai.agent.AIAgent;
import io.kestra.plugin.ai.domain.ChatConfiguration;
import io.kestra.plugin.ai.domain.ModelProvider;
import io.kestra.plugin.ai.embeddings.KestraKVStore;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.image.ImageModel;
import dev.langchain4j.model.output.FinishReason;
import dev.langchain4j.model.output.Response;
import dev.langchain4j.model.output.TokenUsage;
import jakarta.inject.Inject;
import lombok.NoArgsConstructor;
import lombok.experimental.SuperBuilder;

import static org.assertj.core.api.Assertions.assertThat;

@ResourceLock("kestra-h2-flyway")
@KestraTest
class ChatCompletionThinkingTest {
    @Inject
    private TestRunContextFactory runContextFactory;

    @Test
    void ragChatCompletionReturnsThinking() throws Exception {
        RunContext runContext = runContextFactory.of("io.kestra.plugin.ai.rag", Map.of());

        var rag = ChatCompletion.builder()
            .chatProvider(ThinkingProvider.builder().type(ThinkingProvider.class.getName()).modelName(Property.ofValue("fake")).build())
            .embeddings(KestraKVStore.builder().kvName(Property.ofValue("thinking-" + IdUtils.create())).build())
            .chatConfiguration(ChatConfiguration.builder().returnThinking(Property.ofValue(true)).build())
            .prompt(Property.ofValue("What is the refund window?"))
            .build();

        var output = rag.run(runContext);

        assertThat(output.getTextOutput()).isEqualTo("30 days");
        assertThat(output.getThinking()).isEqualTo("The policy says 30 days.");
    }

    @Test
    void aiAgentReturnsThinking() throws Exception {
        RunContext runContext = runContextFactory.of("io.kestra.plugin.ai.rag", Map.of());

        var agent = AIAgent.builder()
            .provider(ThinkingProvider.builder().type(ThinkingProvider.class.getName()).modelName(Property.ofValue("fake")).build())
            .configuration(ChatConfiguration.builder().returnThinking(Property.ofValue(true)).build())
            .prompt(Property.ofValue("What is the refund window?"))
            .build();

        var output = agent.run(runContext);

        assertThat(output.getThinking()).isEqualTo("The policy says 30 days.");
    }

    @SuperBuilder
    @NoArgsConstructor
    public static class ThinkingProvider extends ModelProvider {
        @Override
        public ChatModel chatModel(RunContext runContext, ChatConfiguration configuration) {
            return new ChatModel() {
                @Override
                public ChatResponse doChat(ChatRequest request) {
                    return ChatResponse.builder()
                        .aiMessage(AiMessage.builder().text("30 days").thinking("The policy says 30 days.").build())
                        .tokenUsage(new TokenUsage(10, 5))
                        .finishReason(FinishReason.STOP)
                        .build();
                }
            };
        }

        @Override
        public ImageModel imageModel(RunContext runContext) {
            throw new UnsupportedOperationException();
        }

        @Override
        public EmbeddingModel embeddingModel(RunContext runContext) {
            return new EmbeddingModel() {
                @Override
                public Response<List<Embedding>> embedAll(List<TextSegment> segments) {
                    return Response.from(segments.stream().map(s -> Embedding.from(new float[]{1f, 0f, 0f})).toList());
                }

                @Override
                public int dimension() {
                    return 3;
                }
            };
        }
    }
}
