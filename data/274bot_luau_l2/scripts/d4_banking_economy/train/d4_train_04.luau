manifest {
    apiVersion = 2,
    name = "Exact Booth Swapper",
    version = "1.0",
    author = "BoothCraft",
    description = "Walk to the nearest bank, open a specific booth, deposit logs, and pull food.",
    category = "Banking",
    tags = { "banking", "booth", "deposit" },
    settings = {
        boothId = { type = "number", default = 2213, min = 1, max = 65535, label = "Booth loc ID" },
        depositItem = { type = "string", default = "Logs", label = "Item to deposit" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        api.walk.nearestBank()
        api.wait()
        local boothId = api.settings.num("boothId", 2213)
        api.bank.openBooth(3221, 3215, 0, boothId, {
            name = "Bank booth",
            action = "Use-quickly",
        })
        api.wait()
        local depItem = api.settings.str("depositItem", "Logs")
        api.bank.deposit(depItem)
        api.bank.withdraw("Lobster", "Withdraw-5")
        api.wait()
        api.bank.closeNow()
        api.log("Deposited", depItem, "and withdrew Lobster at booth", boothId)
        api.stop("Exact booth swap complete")
    end,
}
