"""Small CPU checks for SelfGNN's graph, scoring, padding, and checkpoint behavior."""
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, ROOT)
from models.sequential.SelfGNN import SelfGNN


def fixture():
	train = pd.DataFrame({'user_id': [1, 1, 2, 2], 'item_id': [1, 2, 2, 3], 'time': [0., 1., 2., 3.]})
	heldout = pd.DataFrame({'user_id': [3], 'item_id': [4], 'time': [100.]})
	corpus = SimpleNamespace(data_df={'train': train, 'dev': heldout, 'test': heldout}, n_users=4, n_items=5)
	args = SimpleNamespace(device=torch.device('cpu'), model_path='', buffer=0, history_max=4,
						   num_neg=1, dropout=0, test_all=0, emb_size=8, num_windows=2,
						   gnn_layers=1, num_heads=2, attn_layers=1, edge_dropout=0,
						   sal_weight=.2, sal_hidden_size=4, sal_pairs=2)
	return SelfGNN(args, corpus)


class SelfGNNTest(unittest.TestCase):
	def test_train_only_time_windows_unique_edges(self):
		model = fixture()
		self.assertEqual(model._edges(0)[0].tolist(), [1, 1])
		self.assertEqual(model._edges(0)[1].tolist(), [1, 2])
		self.assertEqual(model._edges(1)[0].tolist(), [2, 2])
		self.assertEqual(model._edges(1)[1].tolist(), [2, 3])

	def test_candidate_permutation_and_padding(self):
		model = fixture().eval()
		feed = {'user_id': torch.tensor([1]), 'item_id': torch.tensor([[1, 3, 4]]),
				'history_items': torch.tensor([[1, 2]]), 'batch_size': 1}
		with torch.no_grad():
			a = model(feed)['prediction']
			feed_perm = dict(feed, item_id=torch.tensor([[4, 1, 3]]))
			b = model(feed_perm)['prediction']
			feed_pad = dict(feed, history_items=torch.tensor([[1, 2, 0, 0]]))
			c = model(feed_pad)['prediction']
		self.assertTrue(torch.allclose(a[:, [2, 0, 1]], b, atol=1e-6))
		self.assertTrue(torch.allclose(a, c, atol=1e-6))

	def test_loss_gradient_and_save_load(self):
		model = fixture()
		feed = {'user_id': torch.tensor([1, 2]), 'item_id': torch.tensor([[1, 4], [3, 1]]),
				'history_items': torch.tensor([[1, 0], [2, 0]]), 'batch_size': 2}
		out = model(feed)
		loss = model.loss(out)
		self.assertTrue(torch.isfinite(loss))
		loss.backward()
		self.assertIsNotNone(model.sal_weight_net[0].weight.grad)
		model.eval()
		with torch.no_grad():
			ref = model(feed)['prediction']
		with tempfile.TemporaryDirectory() as tmp:
			path = os.path.join(tmp, 'selfgnn.pt')
			model.save_model(path)
			clone = fixture().eval()
			clone.load_model(path)
			with torch.no_grad():
				got = clone(feed)['prediction']
		self.assertTrue(torch.allclose(ref, got, atol=1e-6))

	def test_sal_agrees_with_paired_margin_and_stops_teacher_score_gradient(self):
		model = fixture()
		with torch.no_grad():
			for parameter in model.sal_weight_net.parameters():
				parameter.zero_()
		user = torch.zeros((1, 2, model.width))
		user[..., 0] = 1
		short_item = torch.zeros_like(user)
		short_item[..., 0] = torch.tensor([2., 1.])
		long_item = short_item.clone().requires_grad_()
		short_item.requires_grad_()
		loss = model._sal_loss(user, short_item, user, long_item)
		self.assertAlmostEqual(loss.item(), 0.5)
		loss.backward()
		self.assertTrue(torch.allclose(short_item.grad[0, :, 0], torch.tensor([-0.5, 0.5])))
		self.assertIsNone(long_item.grad)


if __name__ == '__main__':
	unittest.main()
