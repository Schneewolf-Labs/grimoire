"""Tests for data collators and tokenization utilities."""

import pytest
from grimoire.data.sft import SFTCollator, PackedSFTCollator, tokenize_sft
from grimoire.data.preference import PreferenceCollator, tokenize_preference
from grimoire.data.kto import KTOCollator, tokenize_kto
from grimoire.data.grpo import GRPOCollator, tokenize_grpo
from grimoire.data.common import truncate_prompt_ids


class TestSFTCollator:
    def test_pads_to_max_length(self):
        collator = SFTCollator(pad_token_id=0)
        features = [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [1, 2, 3]},
            {"input_ids": [4, 5], "attention_mask": [1, 1], "labels": [-100, 5]},
        ]
        batch = collator(features)

        assert batch["input_ids"].shape == (2, 3)
        assert batch["attention_mask"].shape == (2, 3)
        assert batch["labels"].shape == (2, 3)

        # Second sequence should be padded
        assert batch["input_ids"][1].tolist() == [4, 5, 0]
        assert batch["attention_mask"][1].tolist() == [1, 1, 0]
        assert batch["labels"][1].tolist() == [-100, 5, -100]

    def test_single_element_batch(self):
        collator = SFTCollator(pad_token_id=0)
        features = [{"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2]}]
        batch = collator(features)

        assert batch["input_ids"].shape == (1, 2)
        assert batch["input_ids"][0].tolist() == [1, 2]

    def test_equal_lengths_no_padding(self):
        collator = SFTCollator(pad_token_id=0)
        features = [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [1, 2, 3]},
            {"input_ids": [4, 5, 6], "attention_mask": [1, 1, 1], "labels": [4, 5, 6]},
        ]
        batch = collator(features)

        assert batch["input_ids"].shape == (2, 3)
        # No padding needed
        assert (batch["attention_mask"] == 1).all()


class TestPackedSFTCollator:
    def test_packs_multiple_sequences(self):
        collator = PackedSFTCollator(pad_token_id=0, max_length=10)
        features = [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [-100, 2, 3]},
            {"input_ids": [4, 5], "attention_mask": [1, 1], "labels": [-100, 5]},
            {"input_ids": [6, 7, 8], "attention_mask": [1, 1, 1], "labels": [-100, 7, 8]},
        ]
        batch = collator(features)

        # All 3 sequences (total 8 tokens) fit in one row of max_length=10
        assert batch["input_ids"].shape[0] <= 2  # packed into fewer rows
        assert "position_ids" in batch
        assert batch["input_ids"].shape == batch["position_ids"].shape

    def test_position_ids_reset_at_boundaries(self):
        collator = PackedSFTCollator(pad_token_id=0, max_length=10)
        features = [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [1, 2, 3]},
            {"input_ids": [4, 5], "attention_mask": [1, 1], "labels": [4, 5]},
        ]
        batch = collator(features)

        # Both sequences packed into one row
        assert batch["input_ids"].shape[0] == 1
        # Position IDs: [0,1,2] for first seq, [0,1] for second
        pos = batch["position_ids"][0].tolist()
        assert pos[:3] == [0, 1, 2]
        assert pos[3:5] == [0, 1]

    def test_overflow_creates_new_bin(self):
        collator = PackedSFTCollator(pad_token_id=0, max_length=4)
        features = [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [1, 2, 3]},
            {"input_ids": [4, 5, 6], "attention_mask": [1, 1, 1], "labels": [4, 5, 6]},
        ]
        batch = collator(features)

        # 3+3=6 > max_length=4, so two rows
        assert batch["input_ids"].shape[0] == 2

    def test_truncates_long_sequences(self):
        collator = PackedSFTCollator(pad_token_id=0, max_length=3)
        features = [
            {"input_ids": [1, 2, 3, 4, 5], "attention_mask": [1, 1, 1, 1, 1], "labels": [1, 2, 3, 4, 5]},
        ]
        batch = collator(features)

        assert batch["input_ids"].shape == (1, 3)

    def test_preserves_labels(self):
        collator = PackedSFTCollator(pad_token_id=0, max_length=10)
        features = [
            {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2]},
            {"input_ids": [3, 4], "attention_mask": [1, 1], "labels": [-100, 4]},
        ]
        batch = collator(features)

        labels = batch["labels"][0].tolist()
        # First seq labels: [-100, 2], second: [-100, 4]
        assert labels[0] == -100
        assert labels[1] == 2
        assert labels[2] == -100
        assert labels[3] == 4

    def test_padding_uses_correct_values(self):
        collator = PackedSFTCollator(pad_token_id=99, label_pad_token_id=-100, max_length=10)
        features = [
            {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [1, 2]},
            {"input_ids": [3, 4, 5], "attention_mask": [1, 1, 1], "labels": [3, 4, 5]},
        ]
        batch = collator(features)

        row = batch["input_ids"][0]
        # Padding region should use pad_token_id=99
        packed_len = 5  # 2 + 3
        if row.shape[0] > packed_len:
            assert (row[packed_len:] == 99).all()
            assert (batch["labels"][0, packed_len:] == -100).all()
            assert (batch["attention_mask"][0, packed_len:] == 0).all()

    def test_single_sequence(self):
        collator = PackedSFTCollator(pad_token_id=0, max_length=10)
        features = [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [1, 2, 3]},
        ]
        batch = collator(features)

        assert batch["input_ids"].shape == (1, 3)
        assert batch["position_ids"][0].tolist() == [0, 1, 2]


class TestPreferenceCollator:
    def test_pads_chosen_and_rejected_independently(self):
        collator = PreferenceCollator(pad_token_id=0)
        features = [
            {
                "chosen_input_ids": [1, 2, 3], "chosen_attention_mask": [1, 1, 1], "chosen_labels": [-100, 2, 3],
                "rejected_input_ids": [1, 4], "rejected_attention_mask": [1, 1], "rejected_labels": [-100, 4],
            },
            {
                "chosen_input_ids": [5, 6], "chosen_attention_mask": [1, 1], "chosen_labels": [-100, 6],
                "rejected_input_ids": [5, 7, 8, 9], "rejected_attention_mask": [1, 1, 1, 1], "rejected_labels": [-100, 7, 8, 9],
            },
        ]
        batch = collator(features)

        # Chosen padded to max_chosen=3, rejected padded to max_rejected=4
        assert batch["chosen_input_ids"].shape == (2, 3)
        assert batch["rejected_input_ids"].shape == (2, 4)

        # Check padding values
        assert batch["chosen_input_ids"][1].tolist() == [5, 6, 0]
        assert batch["rejected_input_ids"][0].tolist() == [1, 4, 0, 0]
        assert batch["rejected_labels"][0].tolist() == [-100, 4, -100, -100]


class TestTokenizeSFT:
    @pytest.fixture
    def mock_tokenizer(self):
        class MockTokenizer:
            def __call__(self, text, max_length=None, truncation=False, add_special_tokens=True):
                # Simple char-level tokenization for testing
                ids = [ord(c) for c in text[:max_length]] if max_length else [ord(c) for c in text]
                return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        return MockTokenizer()

    def test_text_field_mode(self, mock_tokenizer):
        example = {"text": "hello"}
        result = tokenize_sft(example, mock_tokenizer, text_field="text")

        assert "input_ids" in result
        assert "attention_mask" in result
        assert "labels" in result
        # In text mode, all tokens are in the loss
        assert result["labels"] == result["input_ids"]

    def test_prompt_response_mode(self, mock_tokenizer):
        example = {"prompt": "hi", "response": "there"}
        result = tokenize_sft(example, mock_tokenizer, prompt_field="prompt", response_field="response")

        assert result["labels"][:2] == [-100, -100]  # prompt masked
        assert result["labels"][2:] == [ord(c) for c in "there"]  # response kept

    def test_raises_without_fields(self, mock_tokenizer):
        with pytest.raises(ValueError):
            tokenize_sft({"text": "hello"}, mock_tokenizer)

    def test_prompt_masking_with_bos_token(self):
        """Prompt masking must account for special tokens added by the tokenizer."""
        class BOSTokenizer:
            bos_id = 1

            def __call__(self, text, max_length=None, truncation=False, add_special_tokens=True):
                ids = [ord(c) for c in text]
                if add_special_tokens:
                    ids = [self.bos_id] + ids
                if max_length:
                    ids = ids[:max_length]
                return {"input_ids": ids, "attention_mask": [1] * len(ids)}

        example = {"prompt": "AB", "response": "CD"}
        result = tokenize_sft(example, BOSTokenizer(), prompt_field="prompt", response_field="response")

        # BOS + both prompt tokens masked; previously the last prompt token
        # leaked into the loss (off-by-one when the tokenizer prepends BOS)
        assert result["input_ids"] == [1, ord("A"), ord("B"), ord("C"), ord("D")]
        assert result["labels"] == [-100, -100, -100, ord("C"), ord("D")]

    def test_prompt_trailing_eos_stripped(self):
        """A tokenizer-appended EOS on the prompt must not split prompt and response."""
        class EOSTokenizer:
            eos_token_id = 2

            def __call__(self, text, max_length=None, truncation=False, add_special_tokens=True):
                ids = [ord(c) for c in text]
                if add_special_tokens:
                    ids = ids + [self.eos_token_id]
                if max_length:
                    ids = ids[:max_length]
                return {"input_ids": ids, "attention_mask": [1] * len(ids)}

        example = {"prompt": "AB", "response": "CD"}
        result = tokenize_sft(example, EOSTokenizer(), prompt_field="prompt", response_field="response")

        assert result["input_ids"] == [ord("A"), ord("B"), ord("C"), ord("D")]
        assert result["labels"] == [-100, -100, ord("C"), ord("D")]


class TestTokenizePreference:
    @pytest.fixture
    def mock_tokenizer(self):
        class MockTokenizer:
            def __call__(self, text, max_length=None, truncation=False, add_special_tokens=True):
                ids = [ord(c) for c in text[:max_length]] if max_length else [ord(c) for c in text]
                return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        return MockTokenizer()

    def test_produces_chosen_and_rejected(self, mock_tokenizer):
        example = {"prompt": "q:", "chosen": "good", "rejected": "bad"}
        result = tokenize_preference(example, mock_tokenizer)

        assert "chosen_input_ids" in result
        assert "chosen_labels" in result
        assert "rejected_input_ids" in result
        assert "rejected_labels" in result

    def test_prompt_masked_in_labels(self, mock_tokenizer):
        example = {"prompt": "AB", "chosen": "CD", "rejected": "EF"}
        result = tokenize_preference(example, mock_tokenizer)

        # First 2 tokens (prompt) should be masked
        assert result["chosen_labels"][:2] == [-100, -100]
        assert result["rejected_labels"][:2] == [-100, -100]
        # Response tokens should be kept
        assert result["chosen_labels"][2:] == [ord("C"), ord("D")]
        assert result["rejected_labels"][2:] == [ord("E"), ord("F")]


class TestKTOCollator:
    def test_pads_to_max_length_and_preserves_label(self):
        collator = KTOCollator(pad_token_id=0)
        features = [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [-100, 2, 3], "kto_label": True},
            {"input_ids": [4, 5], "attention_mask": [1, 1], "labels": [-100, 5], "kto_label": False},
        ]
        batch = collator(features)

        assert batch["input_ids"].shape == (2, 3)
        assert batch["attention_mask"].shape == (2, 3)
        assert batch["labels"].shape == (2, 3)
        assert batch["kto_label"].tolist() == [True, False]

        # Second sequence should be padded
        assert batch["input_ids"][1].tolist() == [4, 5, 0]
        assert batch["attention_mask"][1].tolist() == [1, 1, 0]
        assert batch["labels"][1].tolist() == [-100, 5, -100]

    def test_single_element_batch(self):
        collator = KTOCollator(pad_token_id=0)
        features = [{"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2], "kto_label": True}]
        batch = collator(features)

        assert batch["input_ids"].shape == (1, 2)
        assert batch["kto_label"].tolist() == [True]

    def test_equal_lengths_no_padding(self):
        collator = KTOCollator(pad_token_id=0)
        features = [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [1, 2, 3], "kto_label": True},
            {"input_ids": [4, 5, 6], "attention_mask": [1, 1, 1], "labels": [4, 5, 6], "kto_label": False},
        ]
        batch = collator(features)

        assert batch["input_ids"].shape == (2, 3)
        assert (batch["attention_mask"] == 1).all()


class TestPreferenceCollatorCachedRefLogps:
    def test_passes_through_cached_ref_logps(self):
        collator = PreferenceCollator(pad_token_id=0)
        features = [
            {
                "chosen_input_ids": [1, 2, 3], "chosen_attention_mask": [1, 1, 1], "chosen_labels": [-100, 2, 3],
                "rejected_input_ids": [1, 4], "rejected_attention_mask": [1, 1], "rejected_labels": [-100, 4],
                "ref_chosen_logps": -1.5, "ref_rejected_logps": -2.0,
            },
            {
                "chosen_input_ids": [5, 6], "chosen_attention_mask": [1, 1], "chosen_labels": [-100, 6],
                "rejected_input_ids": [5, 7, 8], "rejected_attention_mask": [1, 1, 1], "rejected_labels": [-100, 7, 8],
                "ref_chosen_logps": -1.2, "ref_rejected_logps": -2.5,
            },
        ]
        batch = collator(features)

        assert "ref_chosen_logps" in batch
        assert "ref_rejected_logps" in batch
        assert batch["ref_chosen_logps"].tolist() == pytest.approx([-1.5, -1.2])
        assert batch["ref_rejected_logps"].tolist() == pytest.approx([-2.0, -2.5])

    def test_no_ref_logps_when_not_present(self):
        collator = PreferenceCollator(pad_token_id=0)
        features = [
            {
                "chosen_input_ids": [1, 2], "chosen_attention_mask": [1, 1], "chosen_labels": [-100, 2],
                "rejected_input_ids": [1, 3], "rejected_attention_mask": [1, 1], "rejected_labels": [-100, 3],
            },
        ]
        batch = collator(features)
        assert "ref_chosen_logps" not in batch
        assert "ref_rejected_logps" not in batch


class TestKTOCollatorCachedRefLogps:
    def test_passes_through_cached_ref_logps(self):
        collator = KTOCollator(pad_token_id=0)
        features = [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [-100, 2, 3], "kto_label": True, "ref_logps": -1.5},
            {"input_ids": [4, 5], "attention_mask": [1, 1], "labels": [-100, 5], "kto_label": False, "ref_logps": -2.0},
        ]
        batch = collator(features)

        assert "ref_logps" in batch
        assert batch["ref_logps"].tolist() == pytest.approx([-1.5, -2.0])

    def test_no_ref_logps_when_not_present(self):
        collator = KTOCollator(pad_token_id=0)
        features = [
            {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2], "kto_label": True},
        ]
        batch = collator(features)
        assert "ref_logps" not in batch


class TestTokenizeKTO:
    @pytest.fixture
    def mock_tokenizer(self):
        class MockTokenizer:
            def __call__(self, text, max_length=None, truncation=False, add_special_tokens=True):
                ids = [ord(c) for c in text[:max_length]] if max_length else [ord(c) for c in text]
                return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        return MockTokenizer()

    def test_produces_correct_keys(self, mock_tokenizer):
        example = {"prompt": "AB", "response": "CD", "label": True}
        result = tokenize_kto(example, mock_tokenizer)

        assert "input_ids" in result
        assert "attention_mask" in result
        assert "labels" in result
        assert "kto_label" in result

    def test_prompt_masked_in_labels(self, mock_tokenizer):
        example = {"prompt": "AB", "response": "CD", "label": True}
        result = tokenize_kto(example, mock_tokenizer)

        assert result["labels"][:2] == [-100, -100]
        assert result["labels"][2:] == [ord("C"), ord("D")]

    def test_preserves_label(self, mock_tokenizer):
        desirable = {"prompt": "Q", "response": "A", "label": True}
        undesirable = {"prompt": "Q", "response": "A", "label": False}

        assert tokenize_kto(desirable, mock_tokenizer)["kto_label"] is True
        assert tokenize_kto(undesirable, mock_tokenizer)["kto_label"] is False


class TestGRPOCollator:
    def test_pads_to_max_length(self):
        collator = GRPOCollator(pad_token_id=0)
        features = [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]},
            {"input_ids": [4, 5], "attention_mask": [1, 1]},
        ]
        batch = collator(features)

        assert batch["input_ids"].shape == (2, 3)
        assert batch["attention_mask"].shape == (2, 3)

        # Second sequence should be LEFT-padded (prompts feed generate())
        assert batch["input_ids"][1].tolist() == [0, 4, 5]
        assert batch["attention_mask"][1].tolist() == [0, 1, 1]

    def test_no_labels_in_output(self):
        """GRPO collator should not produce labels (prompt-only)."""
        collator = GRPOCollator(pad_token_id=0)
        features = [{"input_ids": [1, 2], "attention_mask": [1, 1]}]
        batch = collator(features)

        assert "labels" not in batch

    def test_single_element_batch(self):
        collator = GRPOCollator(pad_token_id=0)
        features = [{"input_ids": [1, 2], "attention_mask": [1, 1]}]
        batch = collator(features)

        assert batch["input_ids"].shape == (1, 2)
        assert batch["input_ids"][0].tolist() == [1, 2]

    def test_equal_lengths_no_padding(self):
        collator = GRPOCollator(pad_token_id=0)
        features = [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]},
            {"input_ids": [4, 5, 6], "attention_mask": [1, 1, 1]},
        ]
        batch = collator(features)

        assert batch["input_ids"].shape == (2, 3)
        assert (batch["attention_mask"] == 1).all()

    def test_extra_keys_gathered_as_metadata(self):
        """Non-tensor feature keys become batch["metadata"], one dict per row."""
        collator = GRPOCollator(pad_token_id=0)
        features = [
            {"input_ids": [1, 2], "attention_mask": [1, 1], "expected_stdout": "a"},
            {"input_ids": [3, 4], "attention_mask": [1, 1], "expected_stdout": None},
        ]
        batch = collator(features)

        assert batch["metadata"] == [
            {"expected_stdout": "a"},
            {"expected_stdout": None},
        ]

    def test_no_extra_keys_no_metadata(self):
        """Plain prompt-only features must not grow a metadata entry."""
        collator = GRPOCollator(pad_token_id=0)
        batch = collator([{"input_ids": [1, 2], "attention_mask": [1, 1]}])

        assert "metadata" not in batch


class TestTokenizeSFTTruncation:
    @pytest.fixture
    def mock_tokenizer(self):
        class MockTokenizer:
            def __call__(self, text, max_length=None, truncation=False, add_special_tokens=True):
                ids = [ord(c) for c in text[:max_length]] if max_length else [ord(c) for c in text]
                return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        return MockTokenizer()

    def test_text_field_truncates_to_max_length(self, mock_tokenizer):
        example = {"text": "ABCDEFGHIJ"}  # 10 chars
        result = tokenize_sft(example, mock_tokenizer, max_length=5, text_field="text")

        assert len(result["input_ids"]) == 5
        assert len(result["labels"]) == 5

    def test_prompt_response_truncates_combined(self, mock_tokenizer):
        # prompt=5 chars, response=5 chars, max_length=7 → truncated to 7 total
        example = {"prompt": "ABCDE", "response": "FGHIJ"}
        result = tokenize_sft(
            example, mock_tokenizer, max_length=7, prompt_field="prompt", response_field="response"
        )

        assert len(result["input_ids"]) == 7
        assert len(result["labels"]) == 7

    def test_only_prompt_field_raises_without_response(self, mock_tokenizer):
        with pytest.raises(ValueError):
            tokenize_sft({"prompt": "hello"}, mock_tokenizer, prompt_field="prompt")


class TestTokenizePreferenceCustomFields:
    @pytest.fixture
    def mock_tokenizer(self):
        class MockTokenizer:
            def __call__(self, text, max_length=None, truncation=False, add_special_tokens=True):
                ids = [ord(c) for c in text[:max_length]] if max_length else [ord(c) for c in text]
                return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        return MockTokenizer()

    def test_custom_field_names(self, mock_tokenizer):
        example = {"q": "AB", "win": "CD", "lose": "EF"}
        result = tokenize_preference(
            example, mock_tokenizer,
            prompt_field="q", chosen_field="win", rejected_field="lose"
        )

        assert "chosen_input_ids" in result
        assert "rejected_input_ids" in result
        # prompt "AB" = 2 tokens → first 2 labels masked
        assert result["chosen_labels"][:2] == [-100, -100]
        assert result["rejected_labels"][:2] == [-100, -100]

    def test_max_prompt_length_truncates_prompt(self, mock_tokenizer):
        # prompt = "ABCD" (4 chars), max_prompt_length=2 → the END survives: "CD"
        example = {"prompt": "ABCD", "chosen": "EF", "rejected": "GH"}
        result = tokenize_preference(
            example, mock_tokenizer, max_prompt_length=2
        )

        assert result["chosen_input_ids"] == [ord("C"), ord("D"), ord("E"), ord("F")]
        assert result["rejected_input_ids"] == [ord("C"), ord("D"), ord("G"), ord("H")]
        assert result["chosen_labels"][:2] == [-100, -100]
        assert result["chosen_labels"][2:] == [ord("E"), ord("F")]

    def test_keep_start_restores_previous_behavior(self, mock_tokenizer):
        example = {"prompt": "ABCD", "chosen": "EF", "rejected": "GH"}
        result = tokenize_preference(
            example, mock_tokenizer, max_prompt_length=2, prompt_truncation="keep_start"
        )

        assert result["chosen_input_ids"] == [ord("A"), ord("B"), ord("E"), ord("F")]
        assert result["rejected_input_ids"] == [ord("A"), ord("B"), ord("G"), ord("H")]

    def test_truncates_to_max_length(self, mock_tokenizer):
        example = {"prompt": "AB", "chosen": "CDEFGHIJ", "rejected": "KLMNOPQR"}
        result = tokenize_preference(example, mock_tokenizer, max_length=5)

        assert len(result["chosen_input_ids"]) == 5
        assert len(result["rejected_input_ids"]) == 5


class TestTokenizeKTOCustomFields:
    @pytest.fixture
    def mock_tokenizer(self):
        class MockTokenizer:
            def __call__(self, text, max_length=None, truncation=False, add_special_tokens=True):
                ids = [ord(c) for c in text[:max_length]] if max_length else [ord(c) for c in text]
                return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        return MockTokenizer()

    def test_custom_field_names(self, mock_tokenizer):
        example = {"question": "AB", "answer": "CD", "good": True}
        result = tokenize_kto(
            example, mock_tokenizer,
            prompt_field="question", response_field="answer", label_field="good"
        )

        assert "input_ids" in result
        assert "kto_label" in result
        assert result["kto_label"] is True

    def test_truncates_to_max_length(self, mock_tokenizer):
        example = {"prompt": "AB", "response": "CDEFGHIJ", "label": False}
        result = tokenize_kto(example, mock_tokenizer, max_length=5)

        assert len(result["input_ids"]) == 5
        assert len(result["labels"]) == 5

    def test_label_converts_to_bool(self, mock_tokenizer):
        # label_field value gets cast to bool
        example = {"prompt": "A", "response": "B", "label": 1}
        result = tokenize_kto(example, mock_tokenizer)
        assert result["kto_label"] is True

        example2 = {"prompt": "A", "response": "B", "label": 0}
        result2 = tokenize_kto(example2, mock_tokenizer)
        assert result2["kto_label"] is False


class TestTokenizeGRPO:
    @pytest.fixture
    def mock_tokenizer(self):
        class MockTokenizer:
            def __call__(self, text, max_length=None, truncation=False, add_special_tokens=True):
                ids = [ord(c) for c in text[:max_length]] if max_length else [ord(c) for c in text]
                return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        return MockTokenizer()

    def test_produces_correct_keys(self, mock_tokenizer):
        example = {"prompt": "hello"}
        result = tokenize_grpo(example, mock_tokenizer)

        assert "input_ids" in result
        assert "attention_mask" in result
        assert "labels" not in result

    def test_tokenizes_prompt_only(self, mock_tokenizer):
        example = {"prompt": "AB"}
        result = tokenize_grpo(example, mock_tokenizer)

        assert result["input_ids"] == [ord("A"), ord("B")]
        assert result["attention_mask"] == [1, 1]

    def test_respects_max_prompt_length(self, mock_tokenizer):
        example = {"prompt": "ABCDEF"}
        result = tokenize_grpo(example, mock_tokenizer, max_prompt_length=3)

        assert len(result["input_ids"]) == 3

    def test_custom_prompt_field(self, mock_tokenizer):
        example = {"question": "AB"}
        result = tokenize_grpo(example, mock_tokenizer, prompt_field="question")

        assert result["input_ids"] == [ord("A"), ord("B")]

    def test_metadata_fields_copied_through(self, mock_tokenizer):
        example = {"prompt": "AB", "expected_stdout": "42", "tests": ["t1"]}
        result = tokenize_grpo(
            example, mock_tokenizer, metadata_fields=["expected_stdout", "tests"],
        )

        assert result["expected_stdout"] == "42"
        assert result["tests"] == ["t1"]

    def test_no_metadata_fields_by_default(self, mock_tokenizer):
        example = {"prompt": "AB", "expected_stdout": "42"}
        result = tokenize_grpo(example, mock_tokenizer)

        assert set(result) == {"input_ids", "attention_mask"}


class TestPromptTruncation:
    """Over-long prompts keep their END by default.

    For chat/agent data the end of the prompt is what the response answers:
    the latest user turn, tool results and the assistant generation header.
    Right-truncation kept the system prompt and threw all of that away.
    """

    class CharTokenizer:
        """One token per char; optional BOS prepended on add_special_tokens."""

        def __init__(self, bos_token_id=None):
            self.bos_token_id = bos_token_id

        def __call__(self, text, max_length=None, truncation=False, add_special_tokens=True):
            ids = [ord(c) for c in text]
            if add_special_tokens and self.bos_token_id is not None:
                ids = [self.bos_token_id] + ids
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def test_truncate_prompt_ids_keep_end(self):
        assert truncate_prompt_ids([1, 2, 3, 4, 5], 2) == [4, 5]

    def test_truncate_prompt_ids_keep_start(self):
        assert truncate_prompt_ids([1, 2, 3, 4, 5], 2, mode="keep_start") == [1, 2]

    def test_truncate_prompt_ids_noop_when_short_or_unset(self):
        assert truncate_prompt_ids([1, 2, 3], 3) == [1, 2, 3]
        assert truncate_prompt_ids([1, 2, 3], None) == [1, 2, 3]

    def test_truncate_prompt_ids_preserves_leading_bos(self):
        assert truncate_prompt_ids([0, 1, 2, 3, 4], 3, bos_token_id=0) == [0, 3, 4]

    def test_truncate_prompt_ids_bos_only_kept_when_present(self):
        assert truncate_prompt_ids([1, 2, 3, 4], 2, bos_token_id=0) == [3, 4]

    def test_truncate_prompt_ids_budget_of_one_keeps_last_token(self):
        assert truncate_prompt_ids([0, 1, 2, 3], 1, bos_token_id=0) == [3]

    def test_truncate_prompt_ids_rejects_unknown_mode(self):
        with pytest.raises(ValueError, match="prompt_truncation"):
            truncate_prompt_ids([1, 2, 3], 2, mode="middle")

    def test_chat_prompt_keeps_final_turn_and_generation_header(self):
        prompt = "<sys>rules</sys><user>question?</user><asst>"
        example = {"prompt": prompt, "response": "answer"}
        budget = len("<user>question?</user><asst>")
        result = tokenize_sft(
            example, self.CharTokenizer(), max_prompt_length=budget,
            prompt_field="prompt", response_field="response",
        )

        text = "".join(chr(i) for i in result["input_ids"])
        assert text == "<user>question?</user><asst>answer"
        assert result["labels"][:budget] == [-100] * budget

    def test_sft_keep_end_preserves_bos(self):
        example = {"prompt": "ABCDEF", "response": "XY"}
        result = tokenize_sft(
            example, self.CharTokenizer(bos_token_id=1), max_prompt_length=3,
            prompt_field="prompt", response_field="response",
        )

        assert result["input_ids"] == [1, ord("E"), ord("F"), ord("X"), ord("Y")]
        assert result["labels"] == [-100, -100, -100, ord("X"), ord("Y")]

    def test_kto_keeps_prompt_end(self):
        example = {"prompt": "ABCDEF", "response": "XY", "label": True}
        result = tokenize_kto(example, self.CharTokenizer(), max_prompt_length=2)

        assert result["input_ids"] == [ord("E"), ord("F"), ord("X"), ord("Y")]
        assert result["kto_label"] is True

    def test_grpo_keeps_prompt_end(self):
        result = tokenize_grpo({"prompt": "ABCDEF"}, self.CharTokenizer(bos_token_id=1),
                               max_prompt_length=3)

        assert result["input_ids"] == [1, ord("E"), ord("F")]
        assert result["attention_mask"] == [1, 1, 1]

    def test_grpo_keep_start(self):
        result = tokenize_grpo({"prompt": "ABCDEF"}, self.CharTokenizer(),
                               max_prompt_length=3, prompt_truncation="keep_start")

        assert result["input_ids"] == [ord("A"), ord("B"), ord("C")]


# --- length grouping, reference-cache ordering, shared prompt tokenization --- #

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from grimoire.data import LengthGroupedSampler  # noqa: E402
from grimoire.data.cache import cache_reference_log_probs, _forward_logps  # noqa: E402
from grimoire.data.common import encode_prompt_response, extract_sequence_lengths  # noqa: E402


def _variable_sft_rows(lengths):
    return [
        {"input_ids": [2] * n, "attention_mask": [1] * n, "labels": [-100] + [2] * (n - 1)}
        for n in lengths
    ]


def _batches(indices, batch_size):
    return [indices[i:i + batch_size] for i in range(0, len(indices), batch_size)]


def _padding_tokens(indices, lengths, batch_size):
    return sum(
        max(lengths[i] for i in b) * len(b) - sum(lengths[i] for i in b)
        for b in _batches(indices, batch_size)
    )


class TestExtractSequenceLengths:
    def test_input_ids_rows(self):
        assert extract_sequence_lengths(_variable_sft_rows([3, 1, 5])) == [3, 1, 5]

    def test_preference_rows_take_max(self):
        rows = [
            {"chosen_input_ids": [1, 2], "rejected_input_ids": [1, 2, 3, 4]},
            {"chosen_input_ids": [1, 2, 3], "rejected_input_ids": [1]},
        ]
        assert extract_sequence_lengths(rows) == [4, 3]

    def test_hf_dataset_columns(self):
        from datasets import Dataset
        ds = Dataset.from_dict({"input_ids": [[1], [1, 2, 3], [1, 2]]})
        assert extract_sequence_lengths(ds) == [1, 3, 2]

    def test_empty_and_unknown(self):
        assert extract_sequence_lengths([]) == []
        with pytest.raises(ValueError, match="input_ids"):
            extract_sequence_lengths([{"text": "hi"}])


class TestLengthGroupedSampler:
    def test_every_index_once_per_epoch(self):
        lengths = [(i * 7) % 23 + 1 for i in range(103)]
        sampler = LengthGroupedSampler(None, batch_size=4, lengths=lengths, mega_batch_mult=3)
        for _ in range(3):
            indices = list(sampler)
            assert sorted(indices) == list(range(103))
        assert len(sampler) == 103

    def test_reads_sft_and_preference_datasets(self):
        sft = _variable_sft_rows([5, 1, 9, 3])
        assert sorted(LengthGroupedSampler(sft, batch_size=2)) == [0, 1, 2, 3]
        assert LengthGroupedSampler(sft, batch_size=2).lengths == [5, 1, 9, 3]

        pref = [
            {"chosen_input_ids": [1] * c, "rejected_input_ids": [1] * r}
            for c, r in [(2, 8), (4, 1), (3, 3)]
        ]
        sampler = LengthGroupedSampler(pref, batch_size=2)
        assert sampler.lengths == [8, 4, 3]
        assert sorted(sampler) == [0, 1, 2]

    def test_empty_dataset(self):
        assert list(LengthGroupedSampler([], batch_size=4)) == []

    def test_longest_batch_first(self):
        lengths = [(i * 13) % 97 + 1 for i in range(200)]
        for seed in range(5):
            gen = torch.Generator().manual_seed(seed)
            sampler = LengthGroupedSampler(None, batch_size=8, lengths=lengths, mega_batch_mult=4, generator=gen)
            assert max(lengths[i] for i in list(sampler)[:8]) == max(lengths)

    def test_partial_batch_only_at_end(self):
        lengths = list(range(1, 23))  # 22 = 5 full batches of 4 + 2
        sampler = LengthGroupedSampler(None, batch_size=4, lengths=lengths, mega_batch_mult=2)
        batches = _batches(list(sampler), 4)
        # Batches within a megabatch are sorted, so every full batch is
        # length-homogeneous; the 2-row tail comes last.
        assert len(batches[-1]) == 2
        assert all(len(b) == 4 for b in batches[:-1])

    def test_reduces_padding(self):
        g = torch.Generator().manual_seed(0)
        lengths = torch.randint(1, 512, (1000,), generator=g).tolist()
        random_order = torch.randperm(1000, generator=g).tolist()
        sampler = LengthGroupedSampler(
            None, batch_size=8, lengths=lengths, generator=torch.Generator().manual_seed(1),
        )
        grouped = _padding_tokens(list(sampler), lengths, 8)
        baseline = _padding_tokens(random_order, lengths, 8)
        assert grouped < baseline * 0.2

    def test_reproducible_with_generator_and_varies_by_epoch(self):
        lengths = [(i * 7) % 31 + 1 for i in range(64)]

        def make():
            return LengthGroupedSampler(
                None, batch_size=4, lengths=lengths, mega_batch_mult=2,
                generator=torch.Generator().manual_seed(123),
            )

        a, b = make(), make()
        epoch1 = list(a)
        assert epoch1 == list(b)
        assert list(a) != epoch1  # generator advances between epochs


class _PositionalLM(nn.Module):
    """Tiny causal LM (cumulative-mean context) for reference-cache tests."""

    def __init__(self, vocab_size=32, hidden_size=16):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids, attention_mask=None, use_cache=False, **kwargs):
        h = self.embed(input_ids)
        pos = torch.arange(1, input_ids.size(1) + 1, device=h.device).view(1, -1, 1)
        return type("Out", (), {"logits": self.head(h.cumsum(1) / pos)})()


class TestCacheReferenceOrder:
    @staticmethod
    def _expected(model, rows, prefix):
        """Per-row reference logps, one unpadded row at a time (no sorting)."""
        out = []
        for row in rows:
            out.append(_forward_logps(
                model,
                torch.tensor([row[f"{prefix}input_ids"]]),
                torch.tensor([row[f"{prefix}attention_mask"]]),
                torch.tensor([row[f"{prefix}labels"]]),
                -100,
            ).item())
        return out

    def test_preference_parity_and_order(self):
        from grimoire.data.preference import PreferenceCollator
        torch.manual_seed(0)
        model = _PositionalLM().eval()
        rows = []
        for c, r in [(3, 9), (12, 4), (5, 5), (2, 7), (10, 11), (6, 3), (8, 2)]:
            rows.append({
                "chosen_input_ids": torch.randint(2, 32, (c,)).tolist(),
                "chosen_attention_mask": [1] * c,
                "chosen_labels": [-100] + torch.randint(2, 32, (c - 1,)).tolist(),
                "rejected_input_ids": torch.randint(2, 32, (r,)).tolist(),
                "rejected_attention_mask": [1] * r,
                "rejected_labels": [-100] + torch.randint(2, 32, (r - 1,)).tolist(),
                "row_id": len(rows),
            })
        with torch.no_grad():
            exp_c = self._expected(model, rows, "chosen_")
            exp_r = self._expected(model, rows, "rejected_")

        out = cache_reference_log_probs(model, rows, PreferenceCollator(pad_token_id=0), batch_size=3)

        assert [r["row_id"] for r in out] == list(range(len(rows)))
        assert [r["ref_chosen_logps"] for r in out] == pytest.approx(exp_c, abs=1e-5)
        assert [r["ref_rejected_logps"] for r in out] == pytest.approx(exp_r, abs=1e-5)

    def test_kto_parity_and_order_hf_dataset(self):
        from datasets import Dataset
        from grimoire.data.kto import KTOCollator
        torch.manual_seed(1)
        model = _PositionalLM().eval()
        lengths = [4, 11, 2, 7, 9, 3, 6, 5]
        rows = [
            {
                "input_ids": torch.randint(2, 32, (n,)).tolist(),
                "attention_mask": [1] * n,
                "labels": [-100] + torch.randint(2, 32, (n - 1,)).tolist(),
                "kto_label": i % 2 == 0,
            }
            for i, n in enumerate(lengths)
        ]
        with torch.no_grad():
            expected = self._expected(model, rows, "")

        ds = cache_reference_log_probs(model, Dataset.from_list(rows), KTOCollator(pad_token_id=0), batch_size=3)

        assert [len(x) for x in ds["input_ids"]] == lengths
        assert ds["ref_logps"] == pytest.approx(expected, abs=1e-5)


class TestTokenizePreferenceSharedPrompt:
    class CountingTokenizer:
        bos_token_id = 1
        eos_token_id = 2

        def __init__(self):
            self.calls = []

        def __call__(self, text, add_special_tokens=True, **kwargs):
            self.calls.append((text, add_special_tokens))
            ids = [ord(c) for c in text]
            if add_special_tokens:
                ids = [self.bos_token_id] + ids + [self.eos_token_id]
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    @pytest.mark.parametrize("mode", ["keep_end", "keep_start"])
    def test_parity_with_per_response_encoding(self, mode):
        example = {"prompt": "system: hi; user: question", "chosen": "yes!", "rejected": "nope"}
        tok = self.CountingTokenizer()
        result = tokenize_preference(
            example, tok, max_length=20, max_prompt_length=8, prompt_truncation=mode,
        )
        for side in ("chosen", "rejected"):
            ref = encode_prompt_response(
                self.CountingTokenizer(), example["prompt"], example[side],
                max_length=20, max_prompt_length=8, prompt_truncation=mode,
            )
            assert result[f"{side}_input_ids"] == ref["input_ids"]
            assert result[f"{side}_attention_mask"] == ref["attention_mask"]
            assert result[f"{side}_labels"] == ref["labels"]

    def test_prompt_tokenized_once(self):
        tok = self.CountingTokenizer()
        tokenize_preference({"prompt": "AB", "chosen": "CD", "rejected": "EF"}, tok)
        prompt_calls = [c for c in tok.calls if c[0] == "AB"]
        assert prompt_calls == [("AB", True)]
        assert len(tok.calls) == 3  # prompt once + two responses
