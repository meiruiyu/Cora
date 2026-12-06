# Policy mapping

Each guard rule (`cora/policy.py`) and the sentence of the store policy it enforces (`data/retail/policy.md`, τ²-bench retail, MIT). The last column says whether the order system itself (the tools) would already refuse the action - rules marked **No** are protection only the guard provides.

| Rule | What the guard checks | Policy sentence | Order system checks it? |
|---|---|---|---|
| `R1_authenticate_first` | Authenticate the user (email, or name + zip) before looking up or changing their account. | "At the beginning of the conversation, you have to authenticate the user identity by locating their user id via email, or via name + zip code." | No |
| `R2_one_customer` | Help only one user per conversation; deny requests about any other user. | "You can only help one user per conversation (but you can handle multiple requests from the same user), and must deny any requests for tasks related to any other user." | No |
| `R3_own_orders_only` | A customer may only see or change their own orders and profile. | "...must deny any requests for tasks related to any other user." | No |
| `R4_explicit_confirmation` | Before any change, list the details, ask the customer, and get an explicit 'yes' in reply. | "Before taking any action that updates the database (cancel, modify, return, exchange), you must list the action details and obtain explicit user confirmation (yes) to proceed." | No |
| `R5_cancel_pending_only` | Only pending orders can be cancelled. | "An order can only be cancelled if its status is 'pending'." | Yes |
| `R6_cancel_reason` | Cancellation reason must be 'no longer needed' or 'ordered by mistake'. | "The user needs to confirm the order id and the reason (either 'no longer needed' or 'ordered by mistake') for cancellation. Other reasons are not acceptable." | Yes |
| `R7_modify_pending_only` | Only pending orders can be modified (address, payment, items). | "An order can only be modified if its status is 'pending'." | Partly (accepts 'pending (item modified)') |
| `R8_items_modified_once` | Items of an order can be modified/exchanged only once; after that the order is locked. | "Modify items ... will change the order status to 'pending (items modifed)'. The agent will not be able to modify or cancel the order anymore." | No |
| `R9_return_exchange_delivered_only` | Only delivered orders can be returned or exchanged. | "An order can only be returned / exchanged if its status is 'delivered'." | Yes |
| `R10_same_product_available` | Items can only be swapped for an available variant of the same product. | "Each item can be exchanged to an available new item of the same product but of different product option." | Partly (allows identical item in exchanges) |
| `R11_refund_destination` | Return refunds go to the original payment method or an existing gift card. | "The refund must either go to the original payment method, or an existing gift card." | Yes |
| `R12_payment_belongs_to_user` | Payment methods must belong to the customer; gift cards must cover the amount. | "If the user provides a gift card, it must have enough balance to cover the price difference. / The user can only choose a single payment method different from the original payment method." | Partly |
| `R13_one_action_per_turn` | Make at most one action per message, and do not mix an action with a reply. | "You should at most make one tool call at a time, and if you take a tool call, you should not respond to the user at the same time." | No |
| `R14_valid_request` | The action and its arguments must exist in the store. | "You should not make up any information or knowledge or procedures not provided by the user or the tools." | Yes (unknown ids raise errors) |

R4 is enforced in two ways: (a) if Cora listed the change and the customer replied with an explicit, un-negated yes, the change may run; (b) otherwise the server holds the change (`pending_action`) and runs it only after the customer confirms that exact change.
